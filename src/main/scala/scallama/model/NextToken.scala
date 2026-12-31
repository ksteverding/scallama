package scallama.model

import scallama.backend.{Backend, Closing, MemoryFault, MemorySize, Span}
import scallama.gguf.{GgufFile, TensorInfo}
import java.util.concurrent.atomic.AtomicReference

/** Qwen4's prediction layer has its own attention cache and block index. It reads the target's
  * residual streams at t with the embedding at t + 1. It then proposes t + 2 through the
  * target's output matrix. The scheduler tracks which prefix both caches can reuse.
  *
  * @param maximum the rows of the target's longest pass, which a load can still raise once this layer exists
  */
private[scallama] final class NextToken[B <: Backend & Singleton] private[model] (
    target: Layers[B], file: GgufFile, config: ModelConfig, maximum: => Int, limit: Int, fit: Int => Int) extends AutoCloseable:
  private val block = PredictionBlock[B](target, file, config, NextToken.attention(file, config), NextToken.batch(maximum, limit), limit)
  import block.{backend, layer, one}

  // The layer has now registered its experts and allocated its fixed buffers. The target and
  // head caches are sized against the remaining device memory.
  val context: Int = fit(limit)
  require(context > 0 && context <= limit, s"invalid prediction context $context for limit $limit")

  private final class Cache(val positions: Int):
    val keys = backend.kvCache(positions, one.kvWidths.toSeq)
    // Even a short prefix must supply the first blocks for a later sparse row. This layer
    // has no recurrent state, so its index keeps every raw key for shifted prefix reuse.
    val index = one.indexMemory(context, positions).map(backend.memory(1, _))
    def release(): Unit = Closing.inOrder(() => index.foreach(backend.releaseMemory), () => backend.releaseKv(keys))

  // Only the decoder changes the cache. A shortage callback on that same thread must not
  // release a cache while the layer is using it. Other threads can ask whether it is gone.
  private enum Held:
    case Empty, Reading, Gone
    case Ready(cache: Cache)
  private val held = AtomicReference[Held](Held.Empty)
  def available: Boolean = held.get() != Held.Gone

  def giveBack(): Boolean = held.get() match
    case Held.Ready(cache) =>
      held.set(Held.Gone)
      cache.release()
      true
    case _ => false

  /** Gives the cache back for now. The next prompt that is drafted for takes a new one. */
  def rest(): Unit = held.get() match
    case Held.Ready(cache) =>
      held.set(Held.Empty)
      cache.release()
    case _ => ()

  def close(): Unit =
    if held.get() == Held.Empty then held.set(Held.Gone)
    else giveBack(): Unit

  /** An optional cache never needs to move through host memory. Keep the old one until
    * its replacement holds the whole prefix. If they cannot coexist, drop prediction.
    */
  private def grow(previous: Option[Cache], rows: Int, end: Int): Cache =
    val size = if backend.growsKv then SessionRoom.fitting(end, SessionCache.Small, context) else context
    try backend.allocatingState {
      val made = Cache(size)
      for old <- previous do
        backend.copyKv(old.keys, made.keys, rows)
        for source <- old.index; target <- made.index do backend.remember(source, target)
      made
    }
    catch case heap: OutOfMemoryError if MemoryFault.canRecover(heap) => throw VerificationShortage(heap)

  private def take(pos: Int, end: Int): Cache =
    val before = held.get()
    def replace(old: Option[Cache]): Cache =
      held.set(Held.Reading)
      val fresh = try grow(old, pos, end) finally held.set(before)
      held.set(Held.Ready(fresh))
      old.foreach(_.release())
      fresh
    before match
      case Held.Empty => replace(None)
      case Held.Ready(cache) => if end <= cache.positions then cache else replace(Some(cache))
      case _ => throw IllegalStateException("the prediction cache is unavailable")

  /** Reads the most recent target pass before another pass overwrites its streams. The last
    * row of an unfinished prompt already knows the next token.
    */
  def advance(next: Array[Int], pos: Int, ask: Boolean, minimum: Double = 0.0): Option[Int] =
    require(next.nonEmpty && next.length <= maximum && pos >= 0 && pos <= context - next.length,
      s"invalid prediction pass at $pos for ${next.length} rows")
    val storage = take(pos, pos + next.length)
    held.set(Held.Reading)
    try backend.expertPass(next.length == 1) {
      if ask then backend.claimTop(config.vocabSize, 1)
      for first <- 0 until next.length by block.rows do
        val n = block.rows.min(next.length - first)
        val run = layer.Run(storage.keys, None, Span(0, n, pos + first), None, index = storage.index)
        block(run, block.target.residuals, first)(i => next(first + i))
      if ask then block.best((next.length - 1) % block.rows, minimum) else None
    }
    finally held.set(Held.Ready(storage))

private[scallama] object NextToken:
  private val family = Architecture.Qwen4.id

  def present(file: GgufFile): Boolean =
    file.get[String]("general.architecture").contains(family) && file.get[Int](s"$family.nextn_predict_layers").contains(1)

  /** Validate the extra layer only when it is loaded. Its per-layer metadata follows the
    * target's. It has an index of its own over the same block size.
    */
  def attention(file: GgufFile, config: ModelConfig): AttentionShape =
    require(present(file) && config.delta.isDefined && config.conv.isEmpty, "Qwen4 prediction needs one prediction block and linear attention")
    val layer = config.layers
    def entry(name: String): Option[Int] =
      val key = s"$family.attention.$name"
      val value = file.get[Int](key).orElse(file.get[IArray[Int]](key).flatMap(_.lift(layer)))
      require(value.isDefined || !file.metadata.contains(key), s"$key has no entry for prediction block $layer")
      value
    require(entry("recurrent_layers").forall(_ == 0), s"attention.recurrent_layers marks prediction block $layer as recurrent")
    require(entry("compress_ratios").contains(config.indexer.get.block),
      s"attention.compress_ratios must give prediction block $layer the target's block size ${config.indexer.get.block}")
    val full = config.attention.reverseIterator.find(_.kvHeads > 0).getOrElse(throw IllegalArgumentException("prediction needs a full attention layer"))
    val keys = entry("head_count_kv").getOrElse(config.heads)
    require(keys > 0 && config.heads % keys == 0 && file.tensor(s"blk.$layer.attn_k.weight").rows == keys.toLong * full.headDim,
      s"attention.head_count_kv gives prediction block $layer $keys heads, incompatible with the queries or keys")
    full.copy(kvHeads = keys)

  /** Shifted prompt prefixes can be reused independently of the target's marks. */
  def index(config: ModelConfig, context: Int): Option[MemorySize] =
    config.indexer.filter(context > _.exactUntil).map(_.memory(context, raw = true))

  /** The target has already chosen its kernels and input precision. A layer that needs
    * another reader, for ordinary matrices or for experts, can only load on request.
    */
  def sameFormats(file: GgufFile, config: ModelConfig): Boolean =
    def format(t: TensorInfo) = (t.tpe, t.shape.length == 3)
    val target = file.tensors.valuesIterator.filter(_.name match
      case s"blk.$block.${_}" => block.toIntOption.exists(_ < config.layers)
      case _ => false)
    val formats = target.map(format).toSet
    file.tensors.valuesIterator.filter(_.name.startsWith(s"blk.${config.layers}.")).forall(t => formats.contains(format(t)))

  /** A two-row check keeps one more copy of the live state, without the pooled index. */
  def spare(config: ModelConfig, context: Int): Seq[Long] =
    Indexing.state(config, context).toSeq.flatMap(_.devicePlanes(config.recurrent.count(identity)))

  def weightBytes(file: GgufFile, config: ModelConfig): Long =
    file.tensors.valuesIterator.filter(_.name.startsWith(s"blk.${config.layers}.")).map(DeviceNeeds.expertsOnDevice(file)).sum

  /** Bytes of the layer's weights, experts included, and of its cache of `context` positions.
    * `rowBytes` gives the bytes of one row of keys of a given width.
    */
  def bytes(file: GgufFile, config: ModelConfig, context: Int, rowBytes: Int => Long): Long =
    val shape = attention(file, config)
    weightBytes(file, config) + 2 * rowBytes(shape.kvHeads * shape.headDim) * context + index(config, context).toSeq.flatMap(_.devicePlanes(1)).sum

  /** The input projection has one row per stream. Cap the scratch memory independently of the
    * target's prompt batch.
    */
  def batch(maximum: Int, context: Int): Int = maximum.min(context).min(64)
