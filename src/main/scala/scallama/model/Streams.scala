package scallama.model

import scallama.loop
import scallama.backend.{Activation, Backend}
import scallama.gguf.Dequant

/** The state of a pass through a model of several residual streams (Qwen4), and what stands
  * where other families normalize and add: a sub-block reads `entered`, the streams joined by
  * its mixer, and what it puts out is added to every stream by the share the mixer gave it.
  * The state is kept here, `maxBatch` rows of all streams, so the pass around the layers
  * (`LayerPass`) sees rows of the model's width before the first layer and after the last.
  */
private[model] final class Streams[B <: Backend & Singleton](val weights: StreamWeights[B], config: ModelConfig, maxBatch: Int):
  val backend: weights.backend.type = weights.backend
  import backend.Buf
  import config.{dim, normEps}
  import weights.size

  private[model] val state: Buf  = backend.alloc(Math.multiplyExact(maxBatch, size.width))
  private val shares: Buf = backend.alloc(maxBatch * size.count)
  /** What the sub-block at hand reads. */
  val entered: Buf        = backend.alloc(maxBatch * dim)

  private val hashed       = config.ngrams.zip(weights.table)
  private val lookedUp     = new Array[Float](if hashed.isEmpty then 0 else maxBatch * dim)
  private val ngrams: Buf  = backend.alloc((maxBatch * dim).min(lookedUp.length).max(1))
  private val gate: Buf    = backend.alloc((maxBatch * weights.widestShared).max(1))
  private val up: Buf      = backend.alloc((maxBatch * weights.widestShared).max(1))
  private val share: Buf   = backend.alloc(maxBatch)
  private val ofShared: Buf = backend.alloc(maxBatch * dim)

  /** Starts a pass from the `n` embedded rows of `x`. `rows` are the rows of the n-gram table
    * for each of them, head after head (`NgramShape.rowsOf`).
    */
  def begin(x: Buf, n: Int, rows: => Array[Int]): Unit =
    require(n <= maxBatch, "a model of several streams reads a pass in one batch")
    backend.spread(x, n, size, state)
    for (shape, table) <- hashed do
      val chosen = rows
      loop(n * shape.heads)(i => Dequant.row(table, chosen(i), lookedUp, i * shape.width))
      backend.write(ngrams, lookedUp, n * dim)

  /** The streams joined for the first sub-block of layer `l`, after the layer's n-gram
    * embeddings, if it has them, were added to them.
    */
  def enter(l: Int, n: Int, runs: Seq[backend.Continued]): Buf =
    for (shape, own) <- config.ngrams.zip(weights.layers(l).ngrams) do
      backend.ngramInput(state, ngrams, n, runs, size, normEps, own, shape.kernel, shape.size)
    join(weights.layers(l).beforeMixer, n)

  def enterFeedForward(l: Int, n: Int): Buf = join(weights.layers(l).beforeFeedForward, n)

  private def join(mixer: scallama.backend.StreamMixer[backend.Weight], n: Int): Buf =
    backend.mixStreams(state, n, size, normEps, mixer, entered, shares)
    entered

  /** Adds what the sub-block put out to the streams. */
  def leave(out: Buf, n: Int): Unit = backend.addToStreams(state, n, size, out, shares)

  /** Join the shared expert to the routed ones before distributing the row to its streams. */
  def leaveFeedForward(l: Int, n: Int, out: Buf): Unit =
    weights.layers(l).shared match
      case None => leave(out, n)
      case Some(expert) =>
        backend.matmul(entered, n)(expert.gate -> gate, expert.up -> up, expert.share -> share)
        backend.gatedMatmul(gate, up, n, expert.hidden, Activation.Silu)(expert.down -> ofShared)
        backend.addSharedToStreams(state, n, size, out, shares, ofShared, share)

  /** The streams joined before the output, into `x`: the model's final states. */
  def finish(x: Buf, n: Int): Unit = backend.mixStreams(state, n, size, normEps, weights.beforeOutput, x, shares)

  /** The state after the layer at hand, read for a test: `n` rows of all streams. */
  private[model] def read(n: Int): Array[Float] =
    val values = new Array[Float](n * size.width)
    backend.read(state, 0, values)
    values
