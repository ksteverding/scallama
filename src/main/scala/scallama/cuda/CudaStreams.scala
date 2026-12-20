package scallama.cuda

import scala.collection.mutable
import scallama.backend.{BlockChoice, BlockPlaces, BlockTurn, KvCacheType, NgramWeights, Span, StreamMixer, StreamOps, StreamSize}
import scallama.cuda.CudaBackend.{DevBuf, DevWeight}
import scallama.gguf.GgmlType
import Kernels.{blocks, Warp}

/** Several residual streams on the device (`streams.cu`): what `backend/CpuStreams.scala`
  * computes on the processor; the stretches of a pass are tabled by `remembering`, as for the
  * layers that remember. Products, normalizations and rotations are the `backend`'s; `exact` and `packed`
  * say whether its caches hold float32 or 8-bit rows where they do not hold float16.
  */
private[cuda] final class CudaStreams(memory: DeviceMemory, kernels: Kernels, remembering: Recurrent, backend: CudaBackend, exact: Boolean, packed: => Boolean,
    fusing: Boolean = false) extends StreamOps[DevBuf, DevWeight, Recurrent.State, CudaBackend.DevKv]:
  import CudaStreams.{FewRows, HeadParts, RowParts}
  private lazy val module = kernels.load("streams.cu", if kernels.wideInputs then Map("WIDE_INPUT" -> "1") else Map.empty)
  private lazy val pairing = module.kernel("stream_pair")
  private lazy val spreading = module.kernel("stream_spread")
  private lazy val norm      = module.kernel("stream_norm")
  private lazy val small     = module.kernel("stream_small")
  private lazy val joining   = module.kernel("stream_join")
  private lazy val adding    = module.kernel("stream_add")
  private lazy val gating    = module.kernel("ngram_gate")
  private lazy val conv      = module.kernel("ngram_conv")
  private lazy val history   = module.kernel("ngram_history")
  private lazy val mixNorm   = module.kernel("mix_norm")
  private lazy val mixDown   = Map(GgmlType.Q4_K -> module.kernel("mix_down_q4_k"), GgmlType.Q6_K -> module.kernel("mix_down_q6_k"))
  private lazy val mixUp     = module.kernel("mix_up_q4_k")

  // Scratch of a pass: the normalized streams, a mixer's small product and its gates; and for
  // the n-gram input the keys, the value, the query, what is added and that normalized.
  // A fused mixer's quantized inputs and sums.
  private val Seq(streams, low, gate, keys, value, query, added, steady, means, scores, parts, mixing) = Seq.fill(12)(memory.scratch())
  // The kernels that read chosen blocks, compiled for the most rows a row of a model reads.
  private val reading = mutable.Map.empty[Int, kernels.driver.Module]
  // The same with the kernel for all query heads of a key head, by cells, heads per key head and width.
  private val sharing = mutable.Map.empty[(Int, Int, Int), kernels.driver.Module]
  private def cells(choice: BlockChoice) = choice.most * choice.block + choice.block
  private def chosenKernels(choice: BlockChoice) =
    reading.getOrElseUpdate(cells(choice), kernels.load("chosen.cu", Map("CHOSEN_CELLS" -> cells(choice).toString)))
  // The kernel that attends to chosen blocks: one for all query heads of a key head where that fits.
  private def attendingKernels(choice: BlockChoice, heads: Int, kvHeads: Int, headDim: Int) =
    if CudaStreams.sharesKeys(heads, kvHeads, headDim) then sharing.getOrElseUpdate((cells(choice), heads / kvHeads, headDim),
      kernels.load("chosen.cu", Map("CHOSEN_CELLS" -> cells(choice).toString, "CHOSEN_GROUP" -> (heads / kvHeads).toString, "CHOSEN_WIDTH" -> headDim.toString)))
    else chosenKernels(choice)

  /** Loads what the first pass of `model` would load here: the kernels of its streams and of
    * its chosen blocks (`FirstUse`).
    */
  private[cuda] def prepare(model: scallama.model.ModelConfig): Unit = if model.streams.nonEmpty then
    val _ = module
    for shape <- model.indexer do
      val choice = BlockChoice(shape.heads, shape.headDim, shape.budget / shape.block, shape.block)
      val _ = chosenKernels(choice)
      for a <- model.attention.distinct if a.borrowed.isEmpty && a.kvHeads > 0 && model.heads % a.kvHeads == 0 && a.headDim <= Kernels.MaxBlockThreads do
        val _ = attendingKernels(choice, model.heads, a.kvHeads, a.headDim)

  private def floats(scratch: memory.Scratch, n: Long): DevBuf = DevBuf(scratch(n * 4L))
  private def plain(weights: DevWeight*): Unit =
    require(weights.forall(_.tpe == GgmlType.F32), "the gains and taps of a model of several streams must be F32")

  /** Threads of a block that reads one stream of a row. */
  private def threads(dim: Int): Int = if dim <= 256 then blocks(dim, Warp) * Warp else 256

  private def normalize(x: DevBuf, gain: DevWeight, out: DevBuf, n: Int, size: StreamSize, eps: Float): Unit =
    if n > 0 && size.count > 0 && size.dim > 0 then
      for done <- 0 until n by CudaStreams.MaxGridY do
        val chunk = Math.min(CudaStreams.MaxGridY, n - done)
        val off = done.toLong * size.width
        norm.launch(size.count, chunk, threads(size.dim))(x.ptr.floats(off), gain.ptr, out.ptr.floats(off), size.count, size.dim, eps)

  def checking(live: Recurrent.State, first: Recurrent.State): Recurrent.State = live.copy(first = Some(first))

  def pair(x: DevBuf, streams: DevBuf, embedding: DevWeight, hidden: DevWeight, first: Int, n: Int, size: StreamSize, eps: Float, out: DevBuf): Unit =
    plain(embedding, hidden)
    if n > 0 then pairing.launch(n, 2, if size.width <= 256 then Warp else 256)(
      x.ptr, streams.ptr.floats(first.toLong * size.width), embedding.ptr, hidden.ptr, out.ptr, size.count, size.dim, eps)

  def spread(x: DevBuf, n: Int, size: StreamSize, state: DevBuf): Unit =
    val elems = n.toLong * size.width
    if elems > 0 then spreading.launch(blocks(elems, 256), 1, 256)(x.ptr, state.ptr, elems, size.count, size.dim)

  def mix(state: DevBuf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[DevWeight], mixed: DevBuf, into: DevBuf): Unit =
    plain(mixer.gain)
    if n > 0 && size.count > 0 && size.dim > 0 then
      if fusing && n <= 8 && CudaStreams.fuses(size, mixer) then fused(state, n, size, eps, mixer, mixed, into)
      else apart(state, n, size, eps, mixer, mixed, into)

  // A mixer of a few rows in the three kernels of streams.cu, with the arithmetic of `apart`.
  private[cuda] def fused(state: DevBuf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[DevWeight], mixed: DevBuf, into: DevBuf): Unit =
    import size.{count, dim, width}
    val (lowRows, shareRows) = (mixer.down.rows, mixer.shares.fold(0)(_.rows))
    val elements = n.toLong * width
    val normalized = floats(streams, elements)
    // Keep each array on a 256-byte boundary. Each group of 32 codes has a float scale and sum.
    val scales = ((elements / 8 + 255) / 256) * 256
    val codes = elements * kernels.codeBytes
    val xq = mixing(codes + 2 * scales + 4L * lowRows * n)
    val xd = xq + codes
    val xs = xd + scales
    val raw = xs + scales
    mixNorm.launch(count, n, 256)(state.ptr, mixer.gain.ptr, normalized.ptr, xq, xd, xs, dim, eps)
    val sharedWarps = if width >= 4096 then 4 else if width >= 2048 then 2 else 1
    val downBlocks = lowRows / 4
    mixDown(mixer.down.tpe).launch(downBlocks + (if shareRows > 0 then 1 else 0), n, 4 * sharedWarps * Warp)(
      mixer.down.ptr, mixer.shares.fold(DevPtr.Null)(_.ptr), xq, xd, xs, raw, into.ptr, count, width, lowRows, shareRows, sharedWarps, downBlocks)
    mixUp.launch(dim / 8, n, 8 * Warp)(raw, mixer.up.ptr, normalized.ptr, mixed.ptr, count, dim)

  private[cuda] def apart(state: DevBuf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[DevWeight], mixed: DevBuf, into: DevBuf): Unit =
    if n > 0 && size.count > 0 && size.dim > 0 then
      val (normalized, lows, gates) = (floats(streams, n.toLong * size.width), floats(low, n.toLong * mixer.down.rows), floats(gate, n.toLong * size.width))
      normalize(state, mixer.gain, normalized, n, size, eps)
      backend.matmul(normalized, n)((Seq(mixer.down -> lows) ++ mixer.shares.map(_ -> into))*)
      val (lowElems, shareElems) = (n.toLong * mixer.down.rows, if mixer.shares.isEmpty then 0L else n.toLong * size.count)
      if lowElems.max(shareElems) > 0 then
        small.launch(blocks(lowElems.max(shareElems), 256), 1, 256)(lows.ptr, lowElems, into.ptr, shareElems, size.count)
      backend.matmul(lows, n)(mixer.up -> gates)
      joining.launch(blocks(n.toLong * size.dim, 256), 1, 256)(normalized.ptr, gates.ptr, mixed.ptr, n.toLong * size.dim, size.count, size.dim)

  def add(state: DevBuf, n: Int, size: StreamSize, out: DevBuf, shares: DevBuf): Unit =
    distribute(state, n, size, out, shares, DevPtr.Null, DevPtr.Null)

  def addShared(state: DevBuf, n: Int, size: StreamSize, out: DevBuf, shares: DevBuf, expert: DevBuf, gate: DevBuf): Unit =
    distribute(state, n, size, out, shares, expert.ptr, gate.ptr)

  private def distribute(state: DevBuf, n: Int, size: StreamSize, out: DevBuf, shares: DevBuf, expert: DevPtr, gate: DevPtr): Unit =
    val elems = n.toLong * size.width
    if elems > 0 then adding.launch(blocks(elems, 256), 1, 256)(state.ptr, out.ptr, shares.ptr, expert, gate, elems, size.count, size.dim)

  def ngrams(state: DevBuf, rows: DevBuf, n: Int, runs: Seq[(Recurrent.State, Span)], size: StreamSize, eps: Float, weights: NgramWeights[DevWeight],
      kernel: Int, dilation: Int): Unit =
    import size.{count, dim, width}
    plain(weights.keyGain, weights.queryGain, weights.convGain, weights.taps)
    if n > 0 && count > 0 && dim > 0 && runs.nonEmpty then
      val whole = n.toLong * width
      val (key, offered, asked, add, even) = (floats(keys, whole), floats(value, n.toLong * dim), floats(query, whole), floats(added, whole), floats(steady, whole))
      backend.matmul(rows, n)(weights.key -> key, weights.value -> offered)
      normalize(key, weights.keyGain, key, n, size, eps)
      normalize(state, weights.queryGain, asked, n, size, eps)
      for done <- 0 until n by CudaStreams.MaxGridY do
        val chunk = Math.min(CudaStreams.MaxGridY, n - done)
        gating.launch(count, chunk, threads(dim))(
          key.ptr.floats(done.toLong * width), asked.ptr.floats(done.toLong * width),
          offered.ptr.floats(done.toLong * dim), add.ptr.floats(done.toLong * width), count, dim)
      normalize(add, weights.convGain, even, n, size, eps)
      // A later stretch of the same sequence needs the history the stretch before it left.
      val contiguous = runs.zip(runs.drop(1)).forall((a, b) => a._2.row0 + a._2.n == b._2.row0)
      val together = contiguous && runs.distinctBy(_._1).sizeIs == runs.size
      val kept = (kernel - 1) * dilation
      for batch <- if together then Seq(runs) else runs.map(Seq(_)) do
        val rows = batch.map(_._2.n).sum
        if rows > 0 then
          val first  = batch.head._2.row0
          val placed = remembering.table(batch.map(Recurrent.Run(_, _)))
          val fuseH  = kept > 0 && batch.forall(_._2.n == 1)
          for done <- 0 until rows by CudaStreams.MaxGridY do
            val chunk = Math.min(CudaStreams.MaxGridY, rows - done)
            conv.launch(blocks(width, 256), chunk, 256)(
              state.ptr, add.ptr, even.ptr, placed, batch.length, weights.taps.ptr, first + done, width, kernel, dilation, if fuseH then 1 else 0)
          if kept > 0 && !fuseH then history.launch(blocks(width, 256), batch.length, 256)(even.ptr, placed, width, kernel, dilation, batch.head._1.first.fold(DevPtr.Null)(_.history))

  private def pooledOf(memory: Recurrent.State, slot: Int) = DevBuf(memory.inputs + slot * memory.inputBytes)

  def keep(keys: DevBuf, memory: Recurrent.State, span: Span, slot: Int, choice: BlockChoice, keyGain: DevWeight, eps: Float, turn: BlockTurn,
      places: Option[BlockPlaces]): Unit =
    import choice.{block, dim}
    plain(keyGain)
    val module = chosenKernels(choice)
    val (raw, pooled) = (DevBuf(memory.maps + slot * memory.mapBytes), pooledOf(memory, slot))
    backend.copy(keys, span.row0 * dim, raw, span.pos0 * dim, span.n * dim)
    // The blocks this stretch completes get their key.
    val (from, until) = (span.pos0 / block, (span.pos0 + span.n) / block)
    if until > from then
      val elems = (until - from).toLong * dim
      val fresh = floats(means, elems)
      module.kernel("block_mean").launch(blocks(elems, 256), 1, 256)(raw.ptr, fresh.ptr, elems, from, block, dim)
      backend.rmsNorm(fresh, keyGain, until - from, dim, eps, fresh, 0)
      backend.rope(fresh, Span(0, until - from, from), 1, dim, if places.isEmpty then turn.blocks else turn.rows, turn.pairing, places.map(_.firsts))
      backend.copy(fresh, 0, pooled, from * dim, Math.toIntExact(elems))

  def choose(keys: DevBuf, queries: DevBuf, memory: Recurrent.State, span: Span, slot: Int, choice: BlockChoice, keyGain: DevWeight, queryGain: DevWeight,
      eps: Float, turn: BlockTurn, chosen: DevBuf, places: Option[BlockPlaces]): Unit =
    import choice.{block, dim, heads, most}
    plain(queryGain)
    keep(keys, memory, span, slot, choice, keyGain, eps, turn, places)
    if span.n > 0 then
      val (module, pooled) = (chosenKernels(choice), pooledOf(memory, slot))
      backend.rmsNorm(queries, queryGain, span.n * heads, dim, eps, queries, span.row0 * heads)
      backend.rope(queries, span, heads, dim, turn.rows, turn.pairing, places.map(_.rows))
      // The rows of a long pass at a long context are scored and chosen a piece at a time, so that
      // their scores stay within a bound that the room kept for scratch holds.
      val pieces = CudaStreams.scorePieces(span, block)
      val scored = floats(scores, pieces.map((_, n, stride) => n.toLong * stride.max(1)).max)
      for (k, n, stride) <- pieces do
        if stride > most then
          module.kernel("block_scores").launch(blocks(stride, 256), n, 256)(
            queries.ptr, pooled.ptr, scored.ptr, span.row0 + k, span.pos0 + k, heads, dim, most, block, stride)
        module.kernel("block_choose").launch(n, 1, Kernels.MaxBlockThreads)(scored.ptr, chosen.ptr, span.row0 + k, span.pos0 + k, most, block, stride)

  def attend(q: DevBuf, cache: CudaBackend.DevKv, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, chosen: DevBuf,
      choice: BlockChoice, out: DevBuf): Unit =
    require(cache.paging.isEmpty && !cache.layout.compact, "the card reads chosen blocks from a cache that holds every position")
    require(headDim > 0 && headDim <= Kernels.MaxBlockThreads, s"chosen attention needs one thread per value of a head of width $headDim")
    if span.n > 0 then
      val group  = heads / kvHeads
      val shared = CudaStreams.sharesKeys(heads, kvHeads, headDim)
      val module = attendingKernels(choice, heads, kvHeads, headDim)
      val width = cache.layout.layers(layer).width
      val q8 = packed
      val stride = if q8 then Math.toIntExact(KvCacheType.q8RowBytes(width)) else width
      val keys = cache.k + cache.offsets(layer)
      val values = cache.v + cache.offsets(layer)
      val threads = blocks(headDim, Warp) * Warp
      val slices = if span.n > FewRows then 1 else if shared then HeadParts else RowParts
      val part = floats(parts, span.n.toLong * heads * slices * (headDim + 2))
      val read = module.kernel(CudaStreams.chosenEntry(shared, q8, exact))
      if shared then
        read.launch(kvHeads * slices, span.n, threads)(
          q.ptr, keys, values, part.ptr, chosen.ptr, span.row0, span.pos0, heads, kvHeads, stride, scale, choice.most, choice.block, slices)
      else
        read.launch(heads * slices, span.n, Kernels.MaxBlockThreads)(
          q.ptr, keys, values, part.ptr, chosen.ptr, span.row0, span.pos0, heads, kvHeads, headDim, stride, scale, choice.most, choice.block, slices)
      module.kernel("attend_chosen_merge").launch(heads, span.n, threads)(part.ptr, out.ptr, span.row0, heads, headDim, slices)

private[scallama] object CudaStreams:
  /** Whether a mixer can go through the fused kernels: two to four streams of a
    * multiple of 256, a down product of 256 low rows in Q4_K or Q6_K with shares (if any) of its
    * format, an up product in Q4_K, every weight on the card. Elsewhere it goes apart.
    */
  private[cuda] def fuses(size: StreamSize, mixer: StreamMixer[DevWeight]): Boolean =
    val StreamMixer(_, down, up, shares) = mixer
    size.count >= 2 && size.count <= 4 && size.dim % 256 == 0 &&
      (down.tpe == GgmlType.Q4_K || down.tpe == GgmlType.Q6_K) && down.rows == 256 && down.cols == size.width &&
      up.tpe == GgmlType.Q4_K && up.rows == size.width && up.cols == down.rows &&
      shares.forall(s => s.tpe == down.tpe && s.rows == size.count && s.cols == size.width) &&
      (Seq(down, up) ++ shares).forall(w => !w.staged && !w.rowOnly)

  /** Bytes the block scores of one piece of a pass may take: a pass of 512 rows at the automatic
    * context of 32,768 positions is one piece; near a million positions a piece is 32 rows.
    */
  private val ScoreBytes = 32L << 20
  /** A smaller bound, for a test to cut a short pass into pieces. */
  private[scallama] val scoreBytes: ScopedValue[java.lang.Long] = ScopedValue.newInstance()

  /** The pieces of `span` as (first row in it, rows, blocks a row of the piece may see at most). */
  private[cuda] def scorePieces(span: Span, block: Int): Seq[(Int, Int, Int)] =
    if span.n <= 0 then Seq.empty
    else
      val bound = if scoreBytes.isBound then scoreBytes.get().longValue else ScoreBytes
      val widest = ((span.pos0 + span.n) / block).max(1)
      val rows = (bound / (4L * widest)).max(1L).min(span.n.toLong).toInt
      (0 until span.n by rows).map(k => (k, rows.min(span.n - k), (span.pos0 + k + rows.min(span.n - k)) / block))
  /** Up to so many rows of a stretch are each read in `RowParts` parts (`HeadParts` where all
    * query heads of a key head read together, as a block then holds more heads).
    */
  private val FewRows   = 16
  private val RowParts  = 8
  private val HeadParts = 32
  private val MaxGridY  = 65535

  /** Keep the cache format even when a key tile is too large to share between query heads. */
  private[cuda] def chosenEntry(shared: Boolean, packed: Boolean, exact: Boolean): String =
    if shared then
      if packed then "attend_heads_q8" else if exact then "attend_heads_f32" else "attend_heads_vec"
    else if packed then "attend_chosen_q8" else if exact then "attend_chosen_f32" else "attend_chosen_f16"

  /** Whether the shared-key kernels (`attend_heads_vec`, `attend_heads_f32`,
    * `attend_heads_q8`) take heads of this shape: their shared memory (the queries of a key
    * head, 32 padded rows of keys and their weights) within the 48 KB a block has without
    * asking, a thread per value of a head, and heads read four values at a time.
    */
  private[cuda] def sharesKeys(heads: Int, kvHeads: Int, headDim: Int): Boolean =
    val group = heads / kvHeads
    val bytes = 4L * (group * headDim + 32 * (headDim + 4) + group * 32 + 3 * group) + 4 * 32
    heads % kvHeads == 0 && headDim % 4 == 0 && headDim <= Kernels.MaxBlockThreads && bytes <= 48L * 1024
