package scallama.model

import scallama.backend.HeapMemory
import scallama.{DenseLoading, Embedding, EmbeddingLimits, EmbeddingCancellation, EncoderTiming, Rejection, loop}
import scallama.backend.{Backend, CpuBackend, EncoderLayout, EncoderRegion, EncoderSpans, MeasureMode, StartProgress, Rotation, Span}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import java.util.concurrent.atomic.LongAdder
import scala.annotation.tailrec
import scala.util.Using
import scala.collection.mutable

/** A batch of independent texts, packed row after row. Positions restart at every span.
  * Only the current layer's Q, K and V are kept in memory. There is no decoder session and
  * no final normalization.
  */
private[scallama] final class TextEncoder(val backend: Backend, file: GgufFile, config: ModelConfig, heap: HeapMemory = HeapMemory.live):
  import backend.{Buf, Weight}
  import config.{architecture, dim, ffnDim, heads, layerNormEps}
  private val spilled = new LongAdder
  def cpuFallbacks: Long = spilled.sum()
  private val ops = backend.encoderOps
  private val rotary = architecture == Architecture.NomicBert
  private val pooling = config.pooling.filter(p => p == Pooling.First || p == Pooling.Mean)
    .getOrElse(throw IllegalArgumentException("the text encoder needs CLS or mean pooling"))
  require(architecture.textEncoder && !config.causal && config.attention.forall(a => a.kvHeads == heads && a.headDim * heads == dim),
    "unsupported text encoder attention geometry")

  private def tensor(name: String, rows: Int, cols: Int): TensorInfo =
    val t = file.tensor(name)
    require(t.shape.length <= 2 && t.rows == rows && t.cols == cols, s"$name must have $rows rows of $cols values, got $t")
    t
  private def weight(name: String, rows: Int, cols: Int): Weight = backend.weight(tensor(name, rows, cols))
  private def vector(name: String, width: Int): Weight =
    val t = tensor(name, 1, width)
    require(backend.cudaOrdinal.isEmpty || t.tpe == GgmlType.F32, s"CUDA encoder tensor $name must be F32, got ${t.tpe}")
    backend.weight(t)

  private final class Norm(name: String):
    private val gain = vector(name + ".weight", dim)
    private val bias = vector(name + ".bias", dim)
    def apply(x: Buf, n: Int): Unit = backend.layerNorm(x, gain, bias, n, dim, layerNormEps, x)
    def after(x: Buf, update: Buf, n: Int, projectionBias: Option[Weight]): Unit =
      ops.postNorm(x, update, gain, bias, n, dim, layerNormEps, projectionBias)

  private final class Linear(name: String, in: Int, out: Int):
    val matrix = weight(name + ".weight", out, in)
    val bias = file.tensorOpt(name + ".bias").map(t => vector(t.name, out))

  private val tokens = Dequant.reader(tensor("token_embd.weight", config.vocabSize, dim))
  private val positions = Option.unless(rotary)(Dequant.reader(tensor("position_embd.weight", config.trainedContext, dim)))
  private val segment = new Array[Float](dim)
  Dequant.row(tensor("token_types.weight", file[Int]("tokenizer.ggml.token_type_count"), dim), 0, segment)
  private val inputNorm = Norm("token_embd_norm")

  private final class Scratch(layout: EncoderLayout, view: EncoderRegion => Buf):
    val n = layout.rows
    val x = view(layout.x)
    val q = view(layout.q)
    val k = view(layout.k)
    val v = view(layout.v)
    val mixed = view(layout.mixed)
    val projected = view(layout.projected)
    val hidden = view(layout.up)
    val fused = Option.when(rotary)(view(layout.fused))
    val gate = Option.when(rotary)(view(layout.gate))

  private enum Projections:
    case Separate(q: Linear, k: Linear, v: Linear)
    case Fused(qkv: Linear)

  private final class Block(index: Int):
    private val prefix = s"blk.$index."
    private def linear(name: String, in: Int, out: Int) = Linear(prefix + name, in, out)
    private val qkv = if rotary then Projections.Fused(linear("attn_qkv", dim, 3 * dim))
      else Projections.Separate(linear("attn_q", dim, dim), linear("attn_k", dim, dim), linear("attn_v", dim, dim))
    private val output = linear("attn_output", dim, dim)
    private val attentionNorm = Norm(prefix + "attn_output_norm")
    private val up = linear("ffn_up", dim, ffnDim)
    private val gate = Option.when(rotary)(linear("ffn_gate", dim, ffnDim))
    private val down = linear("ffn_down", ffnDim, dim)
    private val outputNorm = Norm(prefix + "layer_output_norm")
    private val shape = config.attention(index)
    private val attend = ops.bindAttention(heads, shape.headDim, config.attentionScale)
    private val rotation = Option.when(rotary)(Rotation(shape.frequencies(None, None), architecture.ropePairing))

    def matrices: Seq[Weight] =
      val projections = qkv match
        case Projections.Separate(q, k, v) => Seq(q, k, v)
        case Projections.Fused(qkv) => Seq(qkv)
      (projections ++ Seq(output, up) ++ gate :+ down).map(_.matrix)

    def apply(s: Scratch, spans: EncoderSpans[Buf]): Unit =
      import s.{x, n}
      qkv match
        case Projections.Separate(q, k, v) =>
          ops.matmul(x, n)(q.matrix -> s.q, k.matrix -> s.k, v.matrix -> s.v)
          backend.qkvBias(s.q, s.k, s.v, n, dim, dim, Seq(q.bias, k.bias, v.bias))
        case Projections.Fused(projection) =>
          val packed = s.fused.get
          ops.matmul(x, n)(projection.matrix -> packed)
          projection.bias.foreach(backend.addBias(packed, _, n, 3 * dim))
          ops.splitRotary(packed, s.q, s.k, s.v, spans, heads, shape.headDim, rotation.get)
      attend(s.q, s.k, s.v, spans, s.mixed)
      ops.matmul(s.mixed, n)(output.matrix -> s.projected)
      attentionNorm.after(x, s.projected, n, output.bias)
      gate match
        case None => ops.matmul(x, n)(up.matrix -> s.hidden)
        case Some(g) => ops.matmul(x, n)(up.matrix -> s.hidden, g.matrix -> s.gate.get)
      ops.activateProduct(s.hidden, up.bias, s.gate, gate.flatMap(_.bias), n, ffnDim, architecture.activation, down.matrix, s.projected)
      outputNorm.after(x, s.projected, n, down.bias)

  private val hostWorkspace = EmbeddingLimits.forModel(config)
  private val blocks = Vector.tabulate(config.layers)(Block(_))

  def calibrate(measuring: MeasureMode): Unit =
    ops.calibrate(blocks.map(_.matrices), maxRows, measuring)

  private def layout(rows: Int, sentences: Int) = EncoderLayout(rows, sentences, dim, ffnDim, rotary)

  // The engine thread owns these staging arrays. Every pass writes all the input rows it reads.
  private var input = Array.emptyFloatArray
  private val position = new Array[Float](dim)

  private def pass(texts: Vector[Array[Int]], warm: Boolean = false, runLayers: (Scratch, EncoderSpans[Buf]) => Unit = (s, mask) => blocks.foreach(_(s, mask))): Seq[Embedding] =
    val offsets = texts.scanLeft(0)((at, text) => at + text.length)
    val shape = layout(offsets.last, texts.size)
    def run(view: EncoderRegion => Buf): Seq[Embedding] =
      val s = Scratch(shape, view)
      val spans = EncoderTiming("input-rows", s.n) {
        if input.length < shape.x.size then input = new Array[Float](shape.x.size)
        texts.zip(offsets).map { (ids, first) =>
          loop(ids.length) { i =>
            val offset = (first + i) * dim
            tokens(ids(i), input, offset)
            positions.foreach(_(i, position, 0))
            loop(dim)(d => input(offset + d) = (input(offset + d) + segment(d)) + position(d))
          }
          Span(first, ids.length, 0, causal = false)
        }
      }
      val mask = EncoderSpans(spans, view(shape.mask))
      EncoderTiming("upload", s.n) {
        ops.prepare(mask)
        backend.write(s.x, input, shape.x.size)
      }
      EncoderTiming("layers", s.n) {
        inputNorm(s.x, s.n)
        runLayers(s, mask)
      }
      val vectors = EncoderTiming("pool-and-read", s.n)(ops.pool(s.x, mask, dim, pooling, view(shape.pooled), s.q))
      if spans.size == 1 then Vector(Embedding(vectors, s.n))
      else spans.zipWithIndex.map((span, i) => Embedding(vectors.slice(i * dim, (i + 1) * dim), span.n))
    if warm then ops.scratch(shape)(run) else ops.fullScratch(shape)(run)

  /** Checks the layer submission deadline after input preparation and after each layer that
    * is synchronized. Pooling and readback finish outside the deadline and count in wall
    * time.
    */
  def warmup(ids: Array[Int], report: StartProgress, now: () => Long = System.nanoTime): Unit =
    val start = now()
    val submitted = mutable.BitSet.empty
    pass(Vector(ids), true, (s, mask) => blocks.iterator.zipWithIndex.takeWhile { _ =>
      ops.synchronize()
      now() - start < TextEncoder.WarmupMillis * 1_000_000L
    }.foreach { (block, index) =>
      block(s, mask)
      if submitted.add(index) then report.advanced(StartProgress.Step.EncoderWarmup, 1)
    }): Unit

  /** Splits batches between sentences and checks free memory again between passes. If
    * another allocation wins a race, the whole workspace is unwound before either half is
    * retried. An indivisible text can still run when another model occupies the card.
    */
  def embed(texts: Seq[Array[Int]], limit: Int, stable: Boolean = false): Seq[Embedding] =
    require(limit > 0 && limit <= config.trainedContext && texts.forall(t => t.nonEmpty && t.length <= limit))
    Using.Manager { use =>
      lazy val fallback =
        Console.err.println("One complete encoder input cannot fit in device scratch. Computing it on the processor.")
        TextEncoder.processor(use(CpuBackend()), file, config, heap)
      def onProcessor(ids: Array[Int]): Seq[Embedding] =
        EmbeddingCancellation.check()
        val cpu = fallback
        hostWorkspace.check(ids.length, heap)
          .left.foreach(r => throw EmbeddingLimits.Exceeded(r))
        val result = cpu.embed(Seq(ids), limit)
        spilled.increment()
        result
      def compute(batch: Vector[Array[Int]], check: Boolean = true): Seq[Embedding] =
        if check then EmbeddingCancellation.check()
        try pass(batch)
        catch case error: RuntimeException if DenseLoading.shortage(error) =>
          if batch.size == 1 then onProcessor(batch.head)
          else
            val (left, right) = batch.splitAt(batch.size / 2)
            compute(left) ++ compute(right)
      texts match
        case Seq(one) if one.length <= maxRows => compute(Vector(one), check = false)
        case _ =>
          val result = Vector.newBuilder[Embedding]
          @tailrec def pack(rest: List[Array[Int]], batch: Vector[Array[Int]], rows: Int, budget: Option[Long]): Unit = rest match
            case head :: tail if batch.isEmpty && budget.isDefined && head.length > maxRows =>
              result ++= onProcessor(head)
              pack(tail, Vector.empty, 0, ops.budget)
            // Matrix products and attention can change their arithmetic with the total row count.
            // A stable pass has the same shape whatever the lengths of the other texts.
            case head :: tail if batch.isEmpty || (!stable && head.length <= budget.fold(limit)(_ => maxRows) - rows &&
                budget.forall(layout(rows + head.length, batch.size + 1).bytes <= _) && heap.fits(room => hostWorkspace.fits(room, rows + head.length))) =>
              pack(tail, batch :+ head, rows + head.length, budget)
            case _ if batch.nonEmpty =>
              result ++= compute(batch)
              if rest.nonEmpty then pack(rest, Vector.empty, 0, ops.budget)
            case _ => ()
          pack(texts.toList, Vector.empty, 0, ops.budget)
          result.result()
    }.get

  // CUDA grid.y has 65535 entries. The Backend indexes a complete activation with an Int.
  private val maxRows = 65535.min(Int.MaxValue / ffnDim.max(3 * dim))

private[scallama] object TextEncoder:
  val WarmupMillis = 250L


  /** The CPU replay decodes the block weights and input normalization vectors into arrays on the heap. */
  def processor(cpu: CpuBackend, file: GgufFile, config: ModelConfig, heap: HeapMemory = HeapMemory.live): TextEncoder =
    val weights = file.tensors.valuesIterator.filter(t => t.name.startsWith("blk.") || t.name.startsWith("token_embd_norm.")).map(_.elems * 4).sum
    if !heap.fits(_ >= weights) then throw EmbeddingLimits.Exceeded(Rejection.Budget(s"processor embedding weights need $weights bytes of host memory"))
    TextEncoder(cpu, file, config, heap)
