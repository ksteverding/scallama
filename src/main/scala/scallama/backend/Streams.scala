package scallama.backend

/** Several residual streams side by side, as in Qwen4's hyper-connections. A row of the state
  * is `count` vectors of `dim`, one for each stream.
  */
final case class StreamSize(count: Int, dim: Int):
  def width: Int = StreamSize.width(count, dim)

object StreamSize:
  private[scallama] inline def width(count: Int, dim: Int): Int = Math.multiplyExact(count, dim)

/** Attention that reads chosen blocks of a sequence. An indexer has `heads` queries of `dim`,
  * which score the key of every block of `block` rows. Each row reads its `most` best blocks.
  */
final case class BlockChoice(heads: Int, dim: Int, most: Int, block: Int):
  /** The layers' open blocks occupy the end of the recurrent history, after any n-gram rows. */
  private[scallama] def offset(history: Int, layers: Int, slot: Int): Int =
    val start = history - (layers - slot) * (block - 1) * dim
    require(start >= 0, "no room for the open index block")
    start

/** How an indexer's vectors rotate with position. `rows` holds the frequencies of a row's
  * queries. `blocks` holds those of a block's key: a row's frequencies times the number of
  * rows in a block, so that a block's number rotates the key as the position of its first row
  * would. `pairing` says how the values pair. There is one object per layer, because a card
  * keeps a table for each array it is given.
  */
final case class BlockRotation(rows: Array[Double], blocks: Array[Double], pairing: RopePairing)

/** Where the indexer's vectors of a segment are, for a sequence whose rows are not all at
  * their place in it on every axis (because it has an image). It holds the position of each row of
  * the segment and of the first row of each block that the segment completes. That first
  * row's position rotates the block's key.
  */
final case class BlockPlaces(rows: AxisPositions, firsts: AxisPositions)

/** A backend's operations on several streams, which it keeps apart from its other operations
  * (`Backend.streamOps`). They implement `Backend.spread`, `mixStreams`, `addToStreams`,
  * `ngramInput`, `chooseBlocks` and `attendChosen` for buffers `B`, weights `W`, the memories
  * `M` of sequences and their caches `K`.
  */
private[scallama] trait StreamOps[B, W, M, K]:
  def keep(keys: B, memory: M, span: Span, slot: Int, choice: BlockChoice, keyGain: W, eps: Float, turn: BlockRotation, places: Option[BlockPlaces]): Unit
  def choose(keys: B, queries: B, memory: M, span: Span, slot: Int, choice: BlockChoice, keyGain: W, queryGain: W, eps: Float,
      turn: BlockRotation, chosen: B, places: Option[BlockPlaces]): Unit
  def attend(q: B, cache: K, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, chosen: B, choice: BlockChoice, out: B): Unit
  def pair(x: B, streams: B, embedding: W, hidden: W, first: Int, n: Int, size: StreamSize, eps: Float, out: B): Unit
  def spread(x: B, n: Int, size: StreamSize, state: B): Unit
  def mix(state: B, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[W], mixed: B, into: B): Unit
  def add(state: B, n: Int, size: StreamSize, out: B, shares: B): Unit
  def addShared(state: B, n: Int, size: StreamSize, out: B, shares: B, expert: B, gate: B): Unit
  def ngrams(state: B, rows: B, n: Int, runs: Seq[(M, Span)], size: StreamSize, eps: Float, weights: NgramWeights[W], kernel: Int, dilation: Int): Unit

/** A mixer of streams. It joins the streams into one input for a sub-block and says how much
  * of the sub-block's output each stream takes.
  *
  * @param gain   the gain of the normalization of each stream, with `width` values
  * @param down   `rank × width`: the normalized streams, side by side, to a few numbers
  * @param up     `width × rank`: those numbers to a gate for every value of every stream
  * @param shares `count × width`: the normalized streams to one number for each stream. The
  *               mixer before the output has none
  */
final case class StreamMixer[W](gain: W, down: W, up: W, streamGates: Option[W])

/** The weights that add a layer's hashed n-gram embeddings to the streams
  * (`Backend.ngramInput`).
  *
  * @param key   `width × dim`: maps a row's embedding to a key for every stream
  * @param value `dim × dim`: maps the embedding to what the streams receive from it
  * @param taps  `width × kernel`: the convolution over the rows of a sequence. The last tap
  *              is for the row itself
  */
final case class NgramWeights[W](key: W, value: W, keyGain: W, queryGain: W, convGain: W, taps: W)
