package scallama.backend

/** Several residual streams side by side (Qwen4's hyper-connections): a row of the state is
  * `count` vectors of `dim`, one per stream.
  */
final case class StreamSize(count: Int, dim: Int):
  def width: Int = StreamSize.width(count, dim)

object StreamSize:
  private[scallama] inline def width(count: Int, dim: Int): Int = Math.multiplyExact(count, dim)

/** Attention that reads chosen blocks of a sequence: an indexer's `heads` queries of `dim`
  * score the key of every block of `block` rows, and a row reads its `most` best blocks.
  */
final case class BlockChoice(heads: Int, dim: Int, most: Int, block: Int):
  /** The layers' open blocks occupy the end of the recurrent history, after any n-gram rows. */
  private[scallama] def offset(history: Int, layers: Int, slot: Int): Int =
    val start = history - (layers - slot) * (block - 1) * dim
    require(start >= 0, "no room for the open index block")
    start

/** How an indexer's vectors turn with position: the frequencies of a row's queries, those of
  * a block's key (a row's, times the rows of a block, so that a block's number turns it as
  * the position of its first row would), and how the values pair. One object per layer:
  * a card keeps a table for each array it is given.
  */
final case class BlockTurn(rows: Array[Double], blocks: Array[Double], pairing: RopePairing)

/** Where the indexer's vectors of a stretch are, for a sequence whose rows are not all at
  * their place in it on every axis (an image came): each row of the stretch, and the first
  * row of each block the stretch completes, whose place turns the block's key.
  */
final case class BlockPlaces(rows: AxisPositions, firsts: AxisPositions)

/** A backend's operations on several streams, where it keeps them apart from its other
  * operations (`Backend.streamOps`): what `Backend.spread`, `mixStreams`, `addToStreams` and
  * `ngramInput`, `chooseBlocks` and `attendChosen` say, on buffers `B`, weights `W`, the
  * memories `M` of sequences and their caches `K`.
  */
private[scallama] trait StreamOps[B, W, M, K]:
  def keep(keys: B, memory: M, span: Span, slot: Int, choice: BlockChoice, keyGain: W, eps: Float, turn: BlockTurn, places: Option[BlockPlaces]): Unit
  def choose(keys: B, queries: B, memory: M, span: Span, slot: Int, choice: BlockChoice, keyGain: W, queryGain: W, eps: Float,
      turn: BlockTurn, chosen: B, places: Option[BlockPlaces]): Unit
  def attend(q: B, cache: K, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, chosen: B, choice: BlockChoice, out: B): Unit
  def pair(x: B, streams: B, embedding: W, hidden: W, first: Int, n: Int, size: StreamSize, eps: Float, out: B): Unit
  def spread(x: B, n: Int, size: StreamSize, state: B): Unit
  def mix(state: B, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[W], mixed: B, into: B): Unit
  def add(state: B, n: Int, size: StreamSize, out: B, shares: B): Unit
  def addShared(state: B, n: Int, size: StreamSize, out: B, shares: B, expert: B, gate: B): Unit
  def ngrams(state: B, rows: B, n: Int, runs: Seq[(M, Span)], size: StreamSize, eps: Float, weights: NgramWeights[W], kernel: Int, dilation: Int): Unit

/** A mixer of streams: what joins them into the one input of a sub-block and says how much
  * of the sub-block's output each stream takes.
  *
  * @param gain   of the normalization of each stream, `width` values
  * @param down   `rank × width`: the normalized streams, side by side, to a few numbers
  * @param up     `width × rank`: those numbers to a gate for every value of every stream
  * @param shares `count × width`: the normalized streams to one number per stream; the mixer
  *               before the output has none
  */
final case class StreamMixer[W](gain: W, down: W, up: W, shares: Option[W])

/** What makes a layer's hashed n-gram embeddings an addition to the streams
  * (`Backend.ngramInput`).
  *
  * @param key   `width × dim`: a row's embedding to a key for every stream
  * @param value `dim × dim`: the embedding to what the streams are given of it
  * @param taps  `width × kernel`: the convolution over the rows of a sequence, the last tap
  *              for the row itself
  */
final case class NgramWeights[W](key: W, value: W, keyGain: W, queryGain: W, convGain: W, taps: W)
