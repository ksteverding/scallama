package scallama.model

import scallama.backend.{Backend, Span}
import scallama.gguf.GgufFile

/** Qwen4's prediction layer has its own attention cache and block index. It reads the target's
  * residual streams at t with the embedding at t + 1. It then proposes t + 2 through the
  * target's output matrix. The scheduler tracks which prefix both caches can reuse.
  */
private[scallama] final class NextToken[B <: Backend & Singleton] private[model] (
    target: Layers[B], file: GgufFile, config: ModelConfig, maximum: Int, limit: Int, fit: Int => Int) extends AutoCloseable:
  private val block = PredictionBlock[B](target, file, config, NextToken.attention(file, config), NextToken.batch(maximum, limit), limit)
  import block.{backend, layer, one}

  // The layer has now registered its experts and allocated its fixed buffers. The target and
  // head caches are sized against the remaining device memory.
  val context: Int = fit(limit)
  require(context > 0 && context <= limit, s"invalid prediction context $context for limit $limit")
  private val (cache, index) = backend.allocatingState {
    val kv = backend.kvCache(context, one.kvWidths.toSeq)
    (kv, NextToken.index(one, context).map(backend.memory(1, _)))
  }

  def close(): Unit =
    try index.foreach(backend.releaseMemory)
    finally backend.releaseKv(cache)

  /** Reads the most recent target pass before another pass overwrites its streams. The last
    * row of an unfinished prompt already knows the next token.
    */
  def advance(next: Array[Int], pos: Int, ask: Boolean, minimum: Double = 0.0): Option[Int] = backend.expertPass(next.length == 1) {
    require(next.nonEmpty && next.length <= maximum && pos >= 0 && pos <= context - next.length,
      s"invalid prediction pass at $pos for ${next.length} rows")
    if ask then backend.claimTop(config.vocabSize, 1)
    for first <- 0 until next.length by block.rows do
      val n = block.rows.min(next.length - first)
      block(layer.Run(cache, None, Span(0, n, pos + first), None, index = index), block.target.residuals, first)(i => next(first + i))
    if ask then block.best((next.length - 1) % block.rows, minimum) else None
  }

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
  def index(config: ModelConfig, context: Int): Option[scallama.backend.MemorySize] =
    config.indexer.filter(context > _.exactUntil).map(_.memory(context, raw = true))

  /** Bytes of the layer's weights, experts included, and of its cache of `context` positions.
    * `rowBytes` gives the bytes of one row of keys of a given width.
    */
  def bytes(file: GgufFile, config: ModelConfig, context: Int, rowBytes: Int => Long): Long =
    val shape = attention(file, config)
    file.tensors.valuesIterator.filter(_.name.startsWith(s"blk.${config.layers}.")).map(DeviceNeeds.expertsOnDevice(file)).sum +
      2 * rowBytes(shape.kvHeads * shape.headDim) * context + index(config, context).toSeq.flatMap(_.devicePlanes(1)).sum

  /** The input projection has one row per stream. Cap the scratch memory independently of the
    * target's prompt batch.
    */
  def batch(maximum: Int, context: Int): Int = maximum.min(context).min(64)
