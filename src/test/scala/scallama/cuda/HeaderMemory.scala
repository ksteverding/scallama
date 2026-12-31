package scallama.cuda

import java.util.Locale
import java.util.concurrent.atomic.LongAdder
import scala.util.Using
import scallama.{NemoMemory, Sizes}
import scallama.backend.{CpuBackend, ExpertBias, Footprint, KvLayout}
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{BigHeaders, DeviceNeeds, ModelConfig, Transformer}

/** Calculated sizes for the text decoder. No weights, CUDA driver or card are needed. */
object HeaderMemory:
  private[cuda] val contexts = Seq(32768, 262144)
  private val cards = Seq(24, 32, 48, 96)
  private val nodes = Seq(1, 2, 4)
  private val total = 128000000000L
  private[cuda] val spark = total - SharedMemory.kept(total, 6L << 30)

  private[cuda] final case class Session(live: Long, reserve: Long, withinContext: Boolean)

  private[cuda] final case class Estimate(model: BigHeaders.Model, obstacles: String, weights: Long, padded: Long, embedding: Long, table: Long,
      hostExperts: Long, fixed: Long, scratch: Long, longerPass: Long, pools: Seq[ExpertPools.Size], sessions: Seq[Session]):
    val resident: Long = pools.map(s => s.bytes * s.count).sum
    val stage: Long = pools.map(s => s.bytes * s.count).maxOption.getOrElse(0L)
    def base(s: Session): Long = fixed + scratch + s.live + s.reserve + Footprint.ScratchReserve
    def shared(s: Session): Long = base(s) + resident + embedding + table
    def card(s: Session, bytes: Long): String =
      if !s.withinContext then "x"
      else if bytes >= base(s) + resident then "A"
      else if bytes < base(s) + longerPass then "–"
      else
        val plan = ExpertPools.partial(pools, stage, bytes, base(s) + longerPass - Footprint.ScratchReserve, None)
        if plan.staging > 0 then "H" else "C"

    def sparks(s: Session, count: Int): String =
      if !s.withinContext then "x" else if shared(s) <= count * spark then "Y" else "–"

    /** The tokens of conversation that fit on `count` nodes. The sizes grow evenly between the two contexts. */
    def room(count: Int): Long =
      val (short, long) = (shared(sessions.head), shared(sessions.last))
      contexts.head + Math.floorDiv((count * spark - short) * (contexts.last - contexts.head), long - short)

  /** Ask for the same growth and mark allowances as a card with FP16 keys and values.
    * This backend only counts bytes. There is no rounding to device pages.
    */
  private class Counter extends CpuBackend():
    override private[scallama] val cudaOrdinal = Some(0)
    override def kvCacheBytes(layout: KvLayout): Long = layout.elements * 4L

  /** Ask the decoder which weights it loads after the stream gains and taps
    * have been converted to floats. Nothing is uploaded or multiplied.
    */
  private[cuda] class StreamCounter extends CpuBackend():
    val uploaded = LongAdder()
    val scratch = LongAdder()
    override def weight(t: TensorInfo): Weight =
      uploaded.add(DeviceNeeds.onDevice(t))
      CpuBackend.Matrix.mapped(t)
    override def alloc(elems: Int): Buf =
      scratch.add(4L * elems)
      Array.emptyFloatArray

  private def session(file: GgufFile, c: ModelConfig, n: Int, backend: Counter): (Footprint, Session) =
    val fp = DeviceNeeds(file, None, c, Transformer.DefaultBatch, n, _ * 2L)
    val live = fp.cache(n) + backend.recurrentBytes(c.statePlanes(n), 1)
    val reserve =
      if c.nemo.isDefined || c.lightning.isDefined then NemoMemory.reserve(backend, c, n, 1)
      else backend.recurrentBytes(c.markPlanes(n), Transformer.MaxMarks)
    fp -> Session(live, reserve, n <= c.trainedContext)

  /** Expert slot layout across layers. A Q5_0 or Q5_1 down projection takes the space of its Q8_0 form. */
  private def experts(file: GgufFile, c: ModelConfig): Seq[ExpertPools.Size] =
    c.attention.indices.flatMap { i =>
      def named(part: String) = file.tensor(s"blk.$i.ffn_$part")
      file.tensorOpt(s"blk.$i.ffn_up_exps.weight").map { up =>
        val gate = file.tensorOpt(s"blk.$i.ffn_gate_exps.weight")
        val down = named("down_exps.weight")
        val bias = file.tensorOpt(s"blk.$i.ffn_gate_exps.bias").map { b =>
          ExpertBias(named("gate_inp.bias"), b, named("up_exps.bias"), named("down_exps.bias"))
        }
        val set = DevExperts(i, gate.getOrElse(up), up, down, c.experts.get.used, bias, ungated = gate.isEmpty)
        ExpertPools.Size(set.slotBytes, set.count, set.used)
      }
    }

  private[cuda] def estimate(model: BigHeaders.Model): Estimate =
    BigHeaders.open(model.id) { file =>
      val c = ModelConfig.fromGguf(file)
      val sizes = Using.resource(new Counter) { backend =>
        contexts.map(n => session(file, c, n, backend))
      }
      val fp = sizes.head._1
      require(sizes.forall((f, _) => f.weights == fp.weights && f.scratch == fp.scratch))
      val stored = file.storedTensors.values
      val tensors = stored.iterator.map(_.data.byteSize()).toVector
      val alignment = file.get[Int]("general.alignment").getOrElse(32)
      val padded = tensors.map(Sizes.aligned(_, alignment)).sum
      val table = stored.iterator.filter(_.name.startsWith("per_layer_token_embd.")).map(_.data.byteSize()).sum
      val embedding = if file.tensors.contains("output.weight") then file.tensor("token_embd.weight").data.byteSize() else 0L
      // The decoder of a model with several streams or Nemotron-H says itself what it asks for.
      val longer = c.streams.fold(0L)(_ => Using.resource(new StreamCounter) { counted =>
        val decoder = Transformer(counted, file)
        require(decoder.maxPass == Transformer.DefaultBatch)
        require(counted.uploaded.sum() == fp.weights, s"${model.id}: ${counted.uploaded.sum()} bytes of weights, ${fp.weights} planned")
        require(counted.scratch.sum() == fp.scratch, s"${model.id}: ${counted.scratch.sum()} bytes of scratch, ${fp.scratch} planned")
        decoder.longerPassBytes
      })
      if c.lightning.isDefined then Using.resource(new StreamCounter) { counted =>
        val decoder = Transformer(counted, file)
        require(decoder.maxPass == 4 * Transformer.DefaultBatch)
        require(counted.uploaded.sum() == fp.weights, s"${model.id}: ${counted.uploaded.sum()} bytes of weights, ${fp.weights} planned")
        require(counted.scratch.sum() == fp.scratch, s"${model.id}: ${counted.scratch.sum()} bytes of scratch, ${fp.scratch} planned")
      }
      val blocks = c.attention.indices.map(i => s"blk.$i.")
      val host = stored.iterator.filter(t => t.name.contains("_exps") && blocks.exists(t.name.startsWith)).map(_.data.byteSize()).sum
      val pools = experts(file, c)
      require(c.experts.isDefined == pools.nonEmpty)
      Estimate(model, HeaderFormats.obstacles(file), tensors.sum, padded, embedding, table, host, fp.weights, fp.scratch, longer, pools, sizes.map(_._2))
    }

  private def gib(bytes: Long): String = "%.2f".formatLocal(Locale.ROOT, bytes.toDouble / (1L << 30))
  private def thousands(tokens: Long): String = if tokens < 1000 then "–" else s"${tokens / 1000}k"
  private def row(values: Seq[String]): String = values.mkString("| ", " | ", " |")

  private[cuda] def tables(estimates: Seq[Estimate]): String =
    val weights = estimates.map { e =>
      row(Seq(e.model.id, e.model.label, e.obstacles) ++ Seq(e.weights, e.embedding, e.table, e.hostExperts, e.fixed, e.resident, e.stage, e.scratch).map(gib))
    }
    val placement = estimates.map { e =>
      def pair(f: Session => String): String = e.sessions.map(f).mkString(" / ")
      row(Seq(e.model.id, pair(s => gib(s.live)), pair(s => gib(s.reserve)), pair(s => gib(e.base(s))), pair(s => gib(e.shared(s)))) ++
        cards.map(g => pair(s => e.card(s, g.toLong << 30))) ++ nodes.map(n => pair(s => e.sparks(s, n))) ++ nodes.map(n => thousands(e.room(n))))
    }
    val first = Seq("ID", "Model and file label", "Known obstacle", "Weights", "Embedding", "N-gram", "Mapped experts", "Fixed", "All slots", "Stage", "Scratch")
    val second = Seq("ID", "Live", "Reserve", "Card before experts", "Shared") ++ cards.map(_.toString) ++ nodes.map(n => s"×$n") ++ nodes.map(n => s"Tokens ×$n")
    def table(header: Seq[String], body: Seq[String]): String =
      (Seq(row(header), row(header.map(_ => "---"))) ++ body).mkString("\n")
    Seq("## Calculated weights and scratch in GiB", table(first, weights), "## Calculated fit at 32,768 and 262,144 tokens", table(second, placement)).mkString("\n\n")

  def main(args: Array[String]): Unit = println(tables(BigHeaders.models.map(estimate)))
