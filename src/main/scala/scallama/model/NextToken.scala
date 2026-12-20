package scallama.model

import scallama.backend.{Backend, Span}
import scallama.gguf.GgufFile
import scallama.loop

/** Qwen4's prediction layer has its own attention cache and block index. It reads
  * the target's residual streams at t with the embedding at t + 1, then proposes
  * t + 2 through the target's output matrix. The scheduler tracks which prefix both caches can reuse.
  */
private[scallama] final class NextToken[B <: Backend & Singleton] private[model] (
    target: Layers[B], file: GgufFile, config: ModelConfig, maximum: Int, limit: Int, fit: Int => Int) extends AutoCloseable:
  import config.{dim, normEps, vocabSize}

  private val batch = NextToken.batch(maximum, limit)
  private val backend: target.backend.type = target.backend
  private val one = config.copy(attention = IArray(NextToken.attention(file, config)), delta = None, recurrent = IArray(false), ngrams = None, deepstack = 0)
  private val weights = Weights[backend.type](backend, file, one, positions = limit, offset = config.layers)
  private val layer = Layers[backend.type](weights, one, batch)
  private val streams = weights.streamed.get
  private val size = streams.size
  private val gains = new streams.Prediction
  private val x = backend.alloc(batch * dim)
  private val joined = backend.alloc(batch * 2 * size.width)
  private val cpu = new Array[Float](batch * dim)
  private val lastRow = backend.alloc(dim)
  private val scores = backend.alloc(vocabSize)
  private lazy val distribution = new Array[Float](vocabSize)

  // The layer has now registered its experts and allocated its fixed buffers.
  // Size the target and head caches against the remaining device memory.
  val context: Int = fit(limit)
  require(context > 0 && context <= limit, s"invalid prediction context $context for limit $limit")
  private val (cache, index) = backend.allocatingState {
    val kv = backend.kvCache(context, one.kvWidths.toSeq)
    (kv, one.indexMemory(context).map(backend.memory(1, _)))
  }

  def close(): Unit =
    try index.foreach(backend.releaseMemory)
    finally backend.releaseKv(cache)

  /** Consume the most recent target pass before another pass overwrites its streams.
    * The last row of an unfinished prompt already knows the next token.
    */
  def advance(next: Array[Int], pos: Int, ask: Boolean, minimum: Double = 0.0): Option[Int] = backend.expertPass(next.length == 1) {
    require(next.nonEmpty && next.length <= maximum && pos >= 0 && pos <= context - next.length,
      s"invalid prediction pass at $pos for ${next.length} rows")
    if ask then backend.claimTop(vocabSize, 1)
    for first <- 0 until next.length by batch do
      val n = batch.min(next.length - first)
      loop(n)(i => weights.embed(next(first + i), cpu, i * dim))
      backend.write(x, cpu, n * dim)
      backend.pairStreams(x, target.residuals, gains.embedding, gains.hidden, first, n, size, normEps, joined)
      backend.matmul(joined, n * size.count)(gains.projection -> layer.residuals)
      val span = Span(0, n, pos + first)
      layer(0, x, n, Seq(layer.Run(cache, None, span, None, index = index)))
    if ask then
      backend.copy(x, ((next.length - 1) % batch) * dim, lastRow, 0, dim)
      target.multiply(lastRow, 1, dim)(target.weights.output -> scores)
      backend.top(scores, 1, vocabSize, 1).head.indices.headOption.filter { token =>
        minimum <= 0 || {
          backend.read(scores, 0, distribution)
          SpeculativeGenerator.confidence(distribution, token, minimum).isDefined
        }
      }
    else None
  }

private[scallama] object NextToken:
  private val family = Architecture.Qwen4.id

  def present(file: GgufFile): Boolean =
    file.get[String]("general.architecture").contains(family) && file.get[Int](s"$family.nextn_predict_layers").contains(1)

  /** Validate the extra layer only when asked to load it. Its per-layer metadata
    * follows the target's. It has a separate index over the same block size.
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

  /** The input projection has one row per stream. Cap the scratch footprint
    * independently of the target's prompt batch.
    */
  def batch(maximum: Int, context: Int): Int = maximum.min(context).min(64)
