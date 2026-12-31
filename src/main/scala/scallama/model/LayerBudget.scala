package scallama.model

import scallama.backend.{CpuBackend, CpuQ8Kv, KvCacheType, KvPages}
import scallama.gguf.{GgufFile, TensorInfo}

/** The free bytes and the cost of a range both belong to a device. A slab can
  * hold several weights or several pages, so price each complete range.
  */
private[scallama] object LayerBudget:
  /** Reserve fixed bytes for workspace and any allocations outside the range estimate. */
  final case class Room(free: Long, fixed: Long):
    require(free >= 0 && fixed >= 0)

  final case class Device[A](owner: A, room: Room, bytes: Range => Long):
    def fit(range: Range): Option[Use[A]] =
      try
        val cost = bytes(range)
        require(cost >= 0)
        Option.when(cost <= room.free - room.fixed)(Use(owner, room.fixed + cost))
      catch case _: ArithmeticException => None

  final case class Use[A](owner: A, bytes: Long)
  sealed trait Placement[A]
  final case class Single[A](only: Use[A]) extends Placement[A]
  final case class Pair[A](cut: Int, first: Use[A], last: Use[A]) extends Placement[A]

  /** Open sessions with the context and page policy that were priced, including
    * when the whole model fits on one device.
    */
  final class Loaded(val model: Transformer, context: Int, sharing: Boolean):
    def newSession(): model.Session = model.newSession(context, sharing, context, cuts = false, pages = false)

  /** Use one device if possible. Otherwise leave as many bytes as possible on
    * the tighter device. In a tie keep the given order, then the lower cut.
    */
  def choose[A](layers: Int, primary: Device[A], other: Device[A]): Option[Placement[A]] =
    require(layers > 0)
    val all = 0 until layers
    def cuts(first: Device[A], last: Device[A]) =
      (1 until layers).iterator.flatMap { cut =>
        for
          a <- first.fit(0 until cut)
          b <- last.fit(cut until layers)
        yield
          val spare = (first.room.free - a.bytes).min(last.room.free - b.bytes)
          spare -> Pair(cut, a, b)
      }
    primary.fit(all).orElse(other.fit(all)).map(Single(_)).orElse {
      (cuts(primary, other) ++ cuts(other, primary)).maxByOption(_._1).map(_._2)
    }

/** Prices full causal caches at the requested context, without a discount for
  * common prefixes. The request describes the slots to be served together.
  */
private[scallama] final class LayerBudget(val file: GgufFile, val batch: Int, val context: Int, val slots: Int, val sharing: Boolean):
  import LayerBudget.*
  val config = ModelConfig.fromGguf(file)
  LayerSplit.check(file, config, batch, context)
  require(slots > 0, "the layer budget needs at least one slot")
  private val tensors = file.tensors.values.toVector
  private val blocks = Vector.tabulate(config.layers)(i => tensors.filter(_.name.startsWith(s"blk.$i.")))
  private val norm = file.tensorOpt("output_norm.weight").getOrElse(file.tensor("token_embd_norm.weight"))
  private val output = file.tensorOpt("output.weight").getOrElse(file.tensor("token_embd.weight"))
  private val gain = Option.when(config.architecture.normalizesValues)(4L * config.attention.map(_.headDim).max)
  private val signs = file.get[IArray[Int]]("prism.hadamard.sign_widths").toSeq.flatMap(_.toSeq.distinct.map(_ * 4L))

  // Both backends index activation buffers with Int. A residual spans the
  // whole pass, while a projection or a gate holds only one batch.
  private val widest =
    val base = Seq(Batches.ResidualBatches.toLong * config.dim, config.qDim.toLong, config.kvDim.toLong, config.ffnDim.toLong)
    val gates = tensors.collect { case t if t.name.endsWith(".attn_q.weight") || t.name.endsWith(".attn_gate.weight") => t.rows.toLong }
    (base ++ gates ++ signs.map(_ / 4)).max
  require(batch <= Int.MaxValue / widest && config.vocabSize.max(config.dim) <= Int.MaxValue / Transformer.MaxLogitRows,
    "the requested batch or output has more elements than a buffer can hold")

  /** The first owner reads embeddings from the mapped file. Only the last
    * needs device weights for the final norm and the possibly tied output.
    */
  def weights(size: TensorInfo => Long): Range => Seq[Long] =
    val layers = blocks.map(_.map(size))
    val head = Seq(size(norm), size(output))
    range => gain.toSeq ++ range.flatMap(layers) ++ (if range.end == config.layers then head else Nil) ++ signs

  private val layout = SessionCache.layout(config, batch, Transformer.passRows(config, batch))(if sharing then KvPages.BlockSize else context)

  private lazy val cpuWeights = weights(t => 4L * Math.toIntExact(t.elems))

  /** The processor stores each weight and each layer's keys and values in
    * separate arrays. Even with enough total bytes, each length must fit.
    */
  private def cpu(owner: CpuBackend, room: Room): Device[CpuBackend] =
    Device(owner, room, range =>
      val local = layout.keeping(range.contains)
      local.layers.foreach { layer =>
        if owner.kvFormat == KvCacheType.Q8 then Math.toIntExact(CpuQ8Kv.layerBytes(layer))
        else Math.multiplyExact(layer.width, layer.capacity)
      }
      val bytes = owner.kvCacheBytes(local)
      val cache = if sharing then owner.pageAllocation(bytes).cache(context, slots) else Math.multiplyExact(bytes, slots.toLong)
      cpuWeights(range).foldLeft(cache)(Math.addExact)
    )

  def load(primary: CpuBackend, other: CpuBackend, primaryRoom: Room, otherRoom: Room): Option[Loaded] =
    require(primary ne other, "each range needs its own backend")
    require(primary.kvFormat == other.kvFormat, "the two ranges need the same KV format")
    choose(config.layers, cpu(primary, primaryRoom), cpu(other, otherRoom)).map {
      case Single(only) => Transformer(only.owner, file, maxBatch = batch, positions = context)
      case Pair(cut, first, last) => LayerSplit(file, first.owner, last.owner, cut, batch, context)
    }.map(Loaded(_, context, sharing))
