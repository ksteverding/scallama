package scallama.cuda

import scallama.backend.{BlockChoice, Heads, Span}
import scallama.cuda.CudaBackend.{DevBuf, DevKv}

/** Each sequence and layer has its own index and KV cache. The main heads share one list
  * of individual positions for each row.
  */
private[cuda] final class NemoAttention(card: CudaBackend):
  require(!card.setup.packedKv, "NemoChonk attention needs native KV")
  private val exact = card.setup.kernels.exact
  private val module = card.setup.kernels.load(NemoAttention.Source)
  private val estimate = module.kernel("nemo_index")
  private val cutoff = module.kernel("nemo_cutoff")
  private val refine = module.kernel("nemo_refine")
  private val compact = module.kernel("nemo_select")
  private val tile = module.kernel("nemo_attend_tiles")
  private val reduce = module.kernel("nemo_attend_reduce")
  private val score = module.kernel("nemo_scores")
  private val select = module.kernel("nemo_choose")
  private val read = module.kernel("nemo_attend")
  private val scratch = card.arena.scratch(replace = true)

  private def check(span: Span, buf: DevBuf, width: Int): Unit =
    card.setup.driver.floatRange(buf, span.row0.toLong * width, span.n.toLong * width): Unit

  private def validate(span: Span, chosen: DevBuf, choice: BlockChoice): Unit =
    require(choice.block == 1 && choice.heads > 0 && choice.dim > 0 && choice.most > 0)
    require(span.causal && span.row0 >= 0 && span.pos0 >= 0 && span.n >= 0 && span.n <= Kernels.MaxGridY)
    require(span.row0.toLong + span.n <= Int.MaxValue && span.pos0.toLong + span.n <= (1L << 24),
      "chosen positions must be exactly representable as floats")
    if span.n > 0 then check(span, chosen, choice.most)

  /** Append the final index keys, even for a short prefix. Keys are projected and then
    * affine-normalized. Queries are projected from the normalized input, and weights from the
    * original input. The kernel divides these signed weights by the square root of
    * indexHeads × indexDim. The output IDs are in position order, padded with −1.
    */
  def choose(keys: DevBuf, queries: DevBuf, weights: DevBuf, memory: Recurrent.State, span: Span, slot: Int, choice: BlockChoice, chosen: DevBuf): Unit =
    import choice.{heads as indexHeads, dim as indexDim, most}
    validate(span, chosen, choice)
    require(slot >= 0 && slot < memory.layers)
    if span.n > 0 then
      val index = DevBuf(memory.inputs + slot * memory.inputBytes, Some(memory.inputBytes / 4))
      if span.pos0 + span.n > most then
        check(span, queries, Math.multiplyExact(indexHeads, indexDim))
        check(span, weights, indexHeads)
      card.copy(keys, Math.multiplyExact(span.row0, indexDim), index, Math.multiplyExact(span.pos0, indexDim), Math.multiplyExact(span.n, indexDim))
      // Refinement replaces each estimate and error bound by a double key. Round the size up
      // to avoid reallocating on every single-token extension.
      val pieces = CudaStreams.scorePieces(span, 1)
      val bytes = pieces.iterator.collect { case (_, n, stride) if stride > most => n.toLong * stride * 8 }.maxOption
      val scores = bytes.fold(DevPtr.Null)(size => scratch(java.lang.Long.highestOneBit(size - 1) * 2))
      for (first, n, stride) <- pieces do
        val row = span.row0 + first
        val pos = span.pos0 + first
        if stride > most && NemoAttention.estimates(exact, choice) then
          estimate.launch(Kernels.blocks(stride, 16), Kernels.blocks(n, 4), 128)(
            queries.ptr, index.ptr, weights.ptr, scores, row, pos, indexHeads, indexDim, most, stride)
          cutoff.launch(n, 1, 512)(scores, chosen.ptr, row, pos, most, stride)
          refine.launch(Kernels.blocks(stride, 128), n, 128)(
            scores, scores, chosen.ptr, row, pos, most, stride, queries.ptr, index.ptr, weights.ptr)
          compact.launch(n, 1, 512)(scores, chosen.ptr, row, pos, most, stride)
        else
          if stride > most then
            score.launch(Kernels.blocks(stride, 128), n, 128)(queries.ptr, index.ptr, weights.ptr, scores, row, pos, indexHeads, indexDim, most, stride)
          select.launch(n, 1, 256)(scores, chosen.ptr, row, pos, most, stride)

  /** A context no longer than the index budget needs no keys for selection. This keeps the
    * same attention reduction as a longer context with this prefix.
    */
  def prefix(span: Span, choice: BlockChoice, chosen: DevBuf): Unit =
    validate(span, chosen, choice)
    require(span.pos0 + span.n <= choice.most)
    if span.n > 0 then select.launch(span.n, 1, 256)(DevPtr.Null, chosen.ptr, span.row0, span.pos0, choice.most, 0)

  /** Read only the positions that `choose` selected. The pass has stored the unrotated keys and values. */
  def attend(q: DevBuf, cache: DevKv, layer: Int, span: Span, heads: Int, headDim: Int, scale: Float, chosen: DevBuf,
      choice: BlockChoice, out: DevBuf): Unit =
    validate(span, chosen, choice)
    require(heads > 0 && headDim > 0 && headDim <= 256)
    val layout = cache.layout.layers(layer)
    require(cache.paging.isEmpty && !cache.layout.compact && layout.width == headDim && span.pos0.toLong + span.n <= layout.capacity)
    if span.n > 0 then
      val width = Math.multiplyExact(heads, headDim)
      check(span, q, width)
      check(span, out, width)
      val at = cache.offsets(layer)
      val keys = cache.k + at
      val values = cache.v + at
      val fast = NemoAttention.Tiles(heads, headDim, choice.most)
      if !exact && fast.fits(scale) then
        val prefix = fast.prefix(span)
        if prefix > 0 then
          // These lists contain the whole causal prefix. They keep the ordinary attention
          // planner's score stride bounded even on a very long cache.
          val start = span.row0.toLong * width
          val shape = Heads(heads, 1, headDim, Int.MaxValue)
          card.setup.attending(shape, Attention.Call(q.ptr.floats(start), out.ptr.floats(start), keys, values,
            headDim, layout.capacity.min(choice.most), span.copy(n = prefix), heads, 1, headDim, scale, shape.window))
        if prefix < span.n then
          val parts = scratch(fast.bytes(span.n - prefix))
          for first <- prefix until span.n by NemoAttention.Piece do
            val n = NemoAttention.Piece.min(span.n - first)
            val row = span.row0 + first
            tile.launch(fast.count, Kernels.blocks(n, 2), 512)(q.ptr, keys, values, chosen.ptr, parts, row, n, choice.most, 1)
            reduce.launch(heads, n, 256)(q.ptr, keys, values, chosen.ptr, parts, out.ptr, row, choice.most, 1)
      else
        read.launch(heads, span.n, 256)(q.ptr, keys, values, chosen.ptr, out.ptr,
          span.row0, span.pos0, heads, headDim, choice.most, scale, if exact then 0 else 1)

private[cuda] object NemoAttention:
  val Source = KernelCache.Input("nemo_attention.cu")
  private val Piece = 8

  /** Whether the scan with float scores and error bounds has a kernel for this index. Its
    * cutoff needs two entries in the list of chosen positions.
    */
  def estimates(exact: Boolean, choice: BlockChoice): Boolean = !exact && choice.heads == 4 && choice.dim == 128 && choice.most >= 2

  /** How `nemo_attend_tiles` divides the chosen positions of a row. */
  final case class Tiles(heads: Int, dim: Int, most: Int):
    /** The kernels are written for 16 heads of 256 values and have their scale built in. */
    def fits(scale: Float): Boolean = heads == 16 && dim == 256 && most <= 2048 && scale == 0.0625f
    /** The rows at the start of `span` that see every position before them. */
    def prefix(span: Span): Int = (most - span.pos0).max(0).min(span.n)
    def count: Int = Kernels.blocks(most, 16)
    /** The partial sums of the rows of a piece, with four extra values for each head and tile. */
    def bytes(rows: Int): Long = Piece.min(rows).toLong * count * heads * (dim + 4) * 4
