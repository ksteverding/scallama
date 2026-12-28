package scallama.cuda

import scala.collection.mutable
import scallama.Sizes.aligned
import scallama.backend.{BlockChoice, BlockPlaces, BlockTurn, KvCacheType, NgramWeights, Span, StreamMixer, StreamOps, StreamSize}
import scallama.cuda.CudaBackend.{DevBuf, DevWeight}
import scallama.cuda.KernelCache.Input
import scallama.gguf.GgmlType
import scallama.model.ModelConfig
import Kernels.{blocks, Warp}

/** Several residual streams on the device (`streams.cu`). It computes what
  * `backend/CpuStreams.scala` computes on the processor. `remembering` builds the table of the
  * segments of a pass, as it does for the layers that remember. The backend computes
  * products, normalizations and rotations. `exact` and `packed` say whether the backend's caches hold float32 or 8-bit
  * rows where they do not hold float16.
  */
private[cuda] final class CudaStreams(memory: DeviceMemory, kernels: Kernels, remembering: Recurrent, backend: CudaBackend, exact: Boolean, packed: => Boolean,
    fusing: Boolean = false) extends StreamOps[DevBuf, DevWeight, Recurrent.State, CudaBackend.DevKv]:
  import CudaStreams.{attending, readsTogether, scoresInTiles, scoring, streaming, ChoiceSteps, FewRows, HeadParts, PieceRows, RowParts, TileBlocks, TileRows, UnionRows}
  private lazy val module = kernels.load(streaming(kernels.wideInputs))
  private lazy val pairing = module.kernel("stream_pair")
  private lazy val spreading = module.kernel("stream_spread")
  private[cuda] lazy val nemo = NemoAttention(backend)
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

  // Scratch of a pass: the normalized streams, a mixer's small product and its gates. For the
  // n-gram input: the keys, the value, the query, what is added and its normalized form. For a
  // fused mixer: its quantized inputs and its sums.
  private val Seq(streams, low, gate, keys, value, query, added, steady, means, scores, parts, unions, mixing) = Seq.fill(13)(memory.scratch())
  // The kernels that choose blocks and read them, compiled for a model's choice of blocks.
  private val reading = mutable.Map.empty[BlockChoice, kernels.driver.Module]
  // The same map, with the kernel for all query heads of a key head, keyed by heads per key head and width.
  private val sharing = mutable.Map.empty[(BlockChoice, Int, Int), kernels.driver.Module]
  private def chosenKernels(choice: BlockChoice) = reading.getOrElseUpdate(choice, kernels.load(scoring(choice)))
  // The kernel that attends to chosen blocks: one for all query heads of a key head where that fits.
  private def attendingKernels(choice: BlockChoice, heads: Int, kvHeads: Int, headDim: Int) =
    if CudaStreams.sharesKeys(heads, kvHeads, headDim) then sharing.getOrElseUpdate((choice, heads / kvHeads, headDim), kernels.load(attending(choice, heads / kvHeads, headDim)))
    else chosenKernels(choice)

  private def floats(scratch: memory.Scratch, n: Long): DevBuf = DevBuf(scratch(n * 4L))
  private def plain(weights: DevWeight*): Unit =
    require(weights.forall(_.tpe == GgmlType.F32), "the gains and taps of a model of several streams must be F32")

  /** The rows of a pass as (first row, how many), in the pieces that go through the streams' scratch. */
  private def pieces(n: Int): Seq[(Int, Int)] = (0 until n by PieceRows).map(first => (first, PieceRows.min(n - first)))
  /** `buffer` starting at row `first`, where each row holds `width` values. */
  private def from(buffer: DevBuf, first: Int, width: Int): DevBuf = if first == 0 then buffer else DevBuf(buffer.ptr.floats(first.toLong * width))

  /** Threads of a block that reads one stream of a row. */
  private def threads(dim: Int): Int = if dim <= 256 then blocks(dim, Warp) * Warp else 256

  private def normalize(x: DevBuf, gain: DevWeight, out: DevBuf, n: Int, size: StreamSize, eps: Float): Unit =
    if n > 0 && size.count > 0 && size.dim > 0 then
      norm.launch(size.count, n, threads(size.dim))(x.ptr, gain.ptr, out.ptr, size.count, size.dim, eps)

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

  // A mixer for a few rows, run in the three kernels of streams.cu with the arithmetic of `apart`.
  private[cuda] def fused(state: DevBuf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[DevWeight], mixed: DevBuf, into: DevBuf): Unit =
    import size.{count, dim, width}
    val (lowRows, shareRows) = (mixer.down.rows, mixer.shares.fold(0)(_.rows))
    val elements = n.toLong * width
    val normalized = floats(streams, elements)
    // Keep each array on a 256-byte boundary. Each group of 32 codes has a float scale and sum.
    val scales = aligned(elements / 8, 256L)
    val codes = elements * kernels.codeBytes
    val xq = mixing(codes + 2 * scales + 4L * lowRows * n)
    val xd = xq + codes
    val xs = xd + scales
    val raw = xs + scales
    mixNorm.launch(count, n, 256)(state.ptr, mixer.gain.ptr, normalized.ptr, xq, xd, xs, dim, eps)
    val sharedWarps = if width >= 4096 then 4 else if width >= 2048 then 2 else 1
    val downBlocks = lowRows / CudaStreams.DownRows
    mixDown(mixer.down.tpe).launch(downBlocks + (if shareRows > 0 then 1 else 0), n, CudaStreams.DownRows * sharedWarps * Warp)(
      mixer.down.ptr, mixer.shares.fold(DevPtr.Null)(_.ptr), xq, xd, xs, raw, into.ptr, count, width, lowRows, shareRows, sharedWarps, downBlocks)
    mixUp.launch(dim / CudaStreams.MixWarps, n, CudaStreams.MixRank)(raw, mixer.up.ptr, normalized.ptr, mixed.ptr, count, dim)

  private[cuda] def apart(state: DevBuf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[DevWeight], mixed: DevBuf, into: DevBuf): Unit =
    if size.count > 0 && size.dim > 0 then for (first, rows) <- pieces(n) do
      val (normalized, lows, gates) = (floats(streams, rows.toLong * size.width), floats(low, rows.toLong * mixer.down.rows), floats(gate, rows.toLong * size.width))
      val shares = from(into, first, size.count)
      normalize(from(state, first, size.width), mixer.gain, normalized, rows, size, eps)
      backend.matmul(normalized, rows)((Seq(mixer.down -> lows) ++ mixer.shares.map(_ -> shares))*)
      val (lowElems, shareElems) = (rows.toLong * mixer.down.rows, if mixer.shares.isEmpty then 0L else rows.toLong * size.count)
      if lowElems.max(shareElems) > 0 then
        small.launch(blocks(lowElems.max(shareElems), 256), 1, 256)(lows.ptr, lowElems, shares.ptr, shareElems, size.count)
      backend.matmul(lows, rows)(mixer.up -> gates)
      joining.launch(blocks(size.dim, 256), rows, 256)(normalized.ptr, gates.ptr, from(mixed, first, size.dim).ptr, size.count, size.dim)

  def add(state: DevBuf, n: Int, size: StreamSize, out: DevBuf, shares: DevBuf): Unit =
    distribute(state, n, size, out, shares, DevPtr.Null, DevPtr.Null)

  def addShared(state: DevBuf, n: Int, size: StreamSize, out: DevBuf, shares: DevBuf, expert: DevBuf, gate: DevBuf): Unit =
    distribute(state, n, size, out, shares, expert.ptr, gate.ptr)

  private def distribute(state: DevBuf, n: Int, size: StreamSize, out: DevBuf, shares: DevBuf, expert: DevPtr, gate: DevPtr): Unit =
    if n > 0 && size.width > 0 then adding.launch(blocks(size.dim, 256), n, 256)(state.ptr, out.ptr, shares.ptr, expert, gate, size.count, size.dim)

  def ngrams(state: DevBuf, rows: DevBuf, n: Int, runs: Seq[(Recurrent.State, Span)], size: StreamSize, eps: Float, weights: NgramWeights[DevWeight],
      kernel: Int, dilation: Int): Unit =
    plain(weights.keyGain, weights.queryGain, weights.convGain, weights.taps)
    // A run that continues in the next piece finds the history that the piece before it left, as in two passes.
    for (first, count) <- pieces(n) do
      val inside = runs.flatMap { (memory, span) =>
        val (begin, end) = (span.row0.max(first), (span.row0 + span.n).min(first + count))
        Option.when(begin < end)(memory -> Span(begin - first, end - begin, span.pos0 + begin - span.row0))
      }
      ngramPiece(from(state, first, size.width), from(rows, first, size.dim), count, inside, size, eps, weights, kernel, dilation)

  private def ngramPiece(state: DevBuf, rows: DevBuf, n: Int, runs: Seq[(Recurrent.State, Span)], size: StreamSize, eps: Float, weights: NgramWeights[DevWeight],
      kernel: Int, dilation: Int): Unit =
    import size.{count, dim, width}
    if n > 0 && count > 0 && dim > 0 && runs.nonEmpty then
      val whole = n.toLong * width
      val (key, offered, asked, add, even) = (floats(keys, whole), floats(value, n.toLong * dim), floats(query, whole), floats(added, whole), floats(steady, whole))
      backend.matmul(rows, n)(weights.key -> key, weights.value -> offered)
      normalize(key, weights.keyGain, key, n, size, eps)
      normalize(state, weights.queryGain, asked, n, size, eps)
      gating.launch(count, n, threads(dim))(key.ptr, asked.ptr, offered.ptr, add.ptr, count, dim)
      normalize(add, weights.convGain, even, n, size, eps)
      // A later segment of the same sequence needs the history that the segment before it left.
      val contiguous = runs.zip(runs.drop(1)).forall((a, b) => a._2.row0 + a._2.n == b._2.row0)
      val together = contiguous && runs.distinctBy(_._1).sizeIs == runs.size
      val kept = (kernel - 1) * dilation
      for batch <- if together then Seq(runs) else runs.map(Seq(_)) do
        val rows = batch.map(_._2.n).sum
        if rows > 0 then
          val first  = batch.head._2.row0
          val placed = remembering.table(batch.map(Recurrent.Run(_, _)))
          val fuseH  = kept > 0 && batch.forall(_._2.n == 1)
          conv.launch(blocks(width, 256), rows, 256)(
            state.ptr, add.ptr, even.ptr, placed, batch.length, weights.taps.ptr, first, width, kernel, dilation, if fuseH then 1 else 0)
          if kept > 0 && !fuseH then
            val places = batch.head._1.places(_.history)
            history.launch(blocks(width, 256), batch.length, 256)(even.ptr, placed, width, kernel, dilation, places.first, places.firstAt, places.second, places.secondAt)

  private def pooledOf(memory: Recurrent.State, slot: Int) = DevBuf(memory.inputs + slot * memory.inputBytes)

  def keep(keys: DevBuf, memory: Recurrent.State, span: Span, slot: Int, choice: BlockChoice, keyGain: DevWeight, eps: Float, turn: BlockTurn,
      places: Option[BlockPlaces]): Unit = if span.n > 0 then
    import choice.{block, dim}
    plain(keyGain)
    val module = chosenKernels(choice)
    val pooled = pooledOf(memory, slot)
    val (from, until) = (span.pos0 / block, (span.pos0 + span.n) / block)
    val open = span.pos0 % block
    // A prediction layer can go back to a shifted prefix without a recurrent state.
    val full = memory.mapBytes > 0
    val raw = if full then
      val all = DevBuf(memory.maps + slot * memory.mapBytes)
      backend.copy(keys, span.row0 * dim, all, span.pos0 * dim, span.n * dim)
      all
    else
      val offset = choice.offset(Math.toIntExact(memory.historyBytes / 4), memory.layers, slot)
      val previous = DevBuf(memory.history.floats(offset))
      // Only a segment that completes a block begun earlier needs a contiguous copy for block_mean.
      // The n-gram projection and the block means run in different layers and can share scratch.
      val input = if open > 0 && until > from then
        val joined = floats(this.keys, (until - from).toLong * block * dim)
        backend.copy(previous, 0, joined, 0, open * dim)
        backend.copy(keys, span.row0 * dim, joined, open * dim, ((until - from) * block - open) * dim)
        joined
      else this.from(keys, span.row0, dim)

      // A check can go back to either of two rows, even when both blocks have since closed.
      def save(rows: Int, to: DevBuf, live: Boolean): Unit =
        val left = (open + rows) % block
        val added = left.min(rows)
        val held = left - added
        if held > 0 && !live then backend.copy(previous, 0, to, 0, held * dim)
        if added > 0 then backend.copy(keys, (span.row0 + rows - added) * dim, to, held * dim, added * dim)
      for mark <- memory.after do save(mark.rows, DevBuf(mark.state.history.floats(offset)), live = false)
      save(span.n, previous, live = true)
      input
    // The blocks that this segment completes get their key.
    if until > from then
      val elems = (until - from).toLong * dim
      val fresh = floats(means, elems)
      module.kernel("block_mean").launch(blocks(elems, 256), 1, 256)(raw.ptr, fresh.ptr, elems, if full then from else 0, block, dim)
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
      // The rows of a long pass at a long context are scored and chosen one piece at a time.
      // This keeps the scores of one piece within the room kept for scratch.
      val pieces = CudaStreams.scorePieces(span, block)
      val scored = floats(scores, pieces.map((_, n, stride) => n.toLong * stride.max(1)).max)
      for (k, n, stride) <- pieces do
        if stride > most then
          if n > FewRows && scoresInTiles(choice) then
            module.kernel("block_scores_tiled").launch(blocks(stride, TileBlocks), blocks(n, TileRows), CudaStreams.ScoreThreads)(
              queries.ptr, pooled.ptr, scored.ptr, span.row0 + k, span.pos0 + k, n, most, block, stride)
          else
            module.kernel("block_scores").launch(blocks(stride, 256), n, 256)(
              queries.ptr, pooled.ptr, scored.ptr, span.row0 + k, span.pos0 + k, heads, dim, most, block, stride)
        module.kernel("block_choose").launch(n, 1, ChoiceSteps)(scored.ptr, chosen.ptr, span.row0 + k, span.pos0 + k, most, block, stride)

  def attend(q: DevBuf, cache: CudaBackend.DevKv, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, chosen: DevBuf,
      choice: BlockChoice, out: DevBuf): Unit =
    require(cache.paging.isEmpty && !cache.layout.compact, "the card reads chosen blocks from a cache that holds every position")
    require(headDim > 0 && headDim <= Kernels.MaxBlockThreads, s"chosen attention needs one thread per value of a head of width $headDim")
    if choice.block == 1 && kvHeads == 1 && headDim <= 256 && !packed then
      nemo.attend(q, cache, layer, span, heads, headDim, scale, chosen, choice, out)
    else if span.n > 0 then
      val group  = heads / kvHeads
      val shared = CudaStreams.sharesKeys(heads, kvHeads, headDim)
      val module = attendingKernels(choice, heads, kvHeads, headDim)
      val width = cache.layout.layers(layer).width
      val q8 = packed
      val stride = if q8 then Math.toIntExact(KvCacheType.q8RowBytes(width)) else width
      val keys = cache.k + cache.offsets(layer)
      val values = cache.v + cache.offsets(layer)
      if fusing && readsTogether(heads, kvHeads, headDim, choice, span.n, kernels.driver) then
        val groups = blocks(span.n, UnionRows)
        val union = unions(groups.toLong * (UnionRows * (choice.most + 1) + 1) * 4L)
        module.kernel("chosen_union").launch(groups, 1, UnionRows * Warp)(chosen.ptr, union, span.row0, span.pos0, span.n, choice.most, choice.block)
        module.kernel(if q8 then "attend_union_q8" else "attend_union").launch(groups, kvHeads, UnionRows * Warp)(
          q.ptr, keys, values, out.ptr, chosen.ptr, union, span.row0, span.pos0, span.n, heads, stride, scale, choice.most, choice.block)
      else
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
  private def cells(choice: BlockChoice) = choice.most * choice.block + choice.block
  private def streaming(wide: Boolean) = Input("streams.cu", if wide then Map("WIDE_INPUT" -> "1") else Map.empty)
  private def scoring(choice: BlockChoice) = Input("chosen.cu", Map("CHOSEN_CELLS" -> cells(choice).toString, "CHOSEN_MOST" -> choice.most.toString) ++
    Option.when(scoresInTiles(choice))("CHOSEN_INDEX" -> choice.dim.toString))
  private def attending(choice: BlockChoice, group: Int, headDim: Int) =
    Input("chosen.cu", scoring(choice).defines ++ Map("CHOSEN_GROUP" -> group.toString, "CHOSEN_WIDTH" -> headDim.toString))

  /** The kernel files that the passes of `model` load here, for a start that loads them with its other files. */
  private[cuda] def inputs(model: ModelConfig, wide: Boolean): Seq[Input] =
    val nemo = model.nemo.toSeq.flatMap(_ => Seq(streaming(wide), Input("nemo_streams.cu"), Input("nemo_experts.cu"), Input("nemo_delta.cu"), Input("nemo_attention.cu")))
    nemo ++ model.streams.toSeq.map(_ => streaming(wide)) ++ model.streams.flatMap(_ => model.indexer).toSeq.flatMap { shape =>
      val choice = BlockChoice(shape.heads, shape.headDim, shape.budget / shape.block, shape.block)
      val shared = model.attention.distinct.filter(a => a.borrowed.isEmpty && a.kvHeads > 0 && sharesKeys(model.heads, a.kvHeads, a.headDim))
      scoring(choice) +: shared.map(a => attending(choice, model.heads / a.kvHeads, a.headDim))
    }

  /** Whether a mixer can use the fused kernels. It can if there are two to four streams whose
    * dim is a multiple of 256; the down product has 256 low rows in Q4_K or Q6_K, and its
    * shares (if any) have the same format; the up product is in Q4_K; and every weight is on
    * the card. Otherwise the mixer goes apart.
    */
  private[cuda] def fuses(size: StreamSize, mixer: StreamMixer[DevWeight]): Boolean =
    val StreamMixer(_, down, up, shares) = mixer
    size.count >= 2 && size.count <= MixStreams && size.dim % 256 == 0 &&
      (down.tpe == GgmlType.Q4_K || down.tpe == GgmlType.Q6_K) && down.rows == MixRank && down.cols == size.width &&
      up.tpe == GgmlType.Q4_K && up.rows == size.width && up.cols == down.rows &&
      shares.forall(s => s.tpe == down.tpe && s.rows == size.count && s.cols == size.width) &&
      (Seq(down, up) ++ shares).forall(w => !w.staged && !w.rowOnly)

  private[cuda] inline val DownRows = 4 // Rows per block of mix_down, chosen, not measured.

  /** In mix_up_q4_k one thread takes a down product and eight lanes share each stream. */
  private[cuda] inline val MixRank = 256
  private[cuda] val MixWarps = MixRank / Warp
  private[cuda] inline val MixStreams = 4

  /** The bytes that the block scores of one piece of a pass may take. A pass of 512 rows at the
    * automatic context of 32,768 positions is one piece; near a million positions, a piece is 32 rows.
    */
  private val ScoreBytes = 32L << 20
  /** A smaller bound, for a test to cut a short pass into pieces. */
  private[scallama] val scoreBytes: ScopedValue[java.lang.Long] = ScopedValue.newInstance()

  /** The pieces of `span` as (first row in it, rows, the most blocks a row of the piece may see). */
  private[cuda] def scorePieces(span: Span, block: Int): Seq[(Int, Int, Int)] =
    if span.n <= 0 then Seq.empty
    else
      val bound = if scoreBytes.isBound then scoreBytes.get().longValue else ScoreBytes
      val widest = ((span.pos0 + span.n) / block).max(1)
      val rows = (bound / (4L * widest)).max(1L).min(span.n.toLong).toInt
      (0 until span.n by rows).map(k => (k, rows.min(span.n - k), (span.pos0 + k + rows.min(span.n - k)) / block))
  /** Up to this many rows of a segment are each read in `RowParts` parts, or in `HeadParts`
    * where all query heads of a key head read together, since a block then holds more heads.
    */
  private val FewRows   = 16
  private val RowParts  = 8
  private val HeadParts = 32

  /** The rows of a prompt that a mixer or the n-gram input takes at a time. All streams of one
    * row are 32 KB for Qwen4 and are kept three times over (as they were, normalized, their
    * gates), five times with n-grams. The streams of this many rows fit into the second-level
    * cache of a card that has 48 MB, and the scratch does not grow with a longer pass.
    */
  private[cuda] val PieceRows = 512

  /** The rows and blocks that one group of threads scores in `block_scores_tiled`. It is for
    * four heads, with four threads sharing each head's vector, and for as many rows and blocks
    * as shared memory holds.
    */
  private[cuda] val TileRows   = 8
  private[cuda] val TileBlocks = 256
  private[cuda] inline val ScoreThreads = 128 // The copy stride in block_scores_tiled.
  /** Threads that choose a row's blocks, one thread for each step of the scores (CHOOSE_BINS). */
  private[cuda] val ChoiceSteps = 256
  private[cuda] inline val ScoreHeads = 4 // Each query row in block_scores_tiled has this many vectors.
  private[cuda] inline val ScoreStep = 16 // Four lanes read four values each.
  private def scoresInTiles(choice: BlockChoice): Boolean = choice.heads == ScoreHeads && choice.dim % ScoreStep == 0 && choice.dim <= 128

  /** Rows of a prompt that read every block that any of them chose only once (`attend_union`). */
  private[cuda] val UnionRows = 8
  /** The longest block lists for this many rows that `chosen_union` has shared memory for. For
    * longer lists, the file leaves the kernel out.
    */
  private[cuda] val UnionMost = 1000
  private[cuda] inline val UnionMaxGroup = 8 // One tile of query heads.
  private[cuda] inline val UnionMinWidth = 64 // The narrowest width compiled in chosen.cu.
  /** Whether `n` rows are read that way: at most eight query heads of a key head, which the
    * tensor cores take at a time, each with 64, 128 or 256 values (a pass in double needs a
    * thread for each value, and the threads share the copying of a tile evenly), and enough
    * rows that every multiprocessor has some.
    */
  private[cuda] def readsTogether(heads: Int, kvHeads: Int, headDim: Int, choice: BlockChoice, n: Int, driver: Driver): Boolean =
    driver.hasAsyncCopies && n >= driver.multiprocessors && heads % kvHeads == 0 && heads / kvHeads <= UnionMaxGroup && headDim >= UnionMinWidth &&
      UnionRows * Warp % headDim == 0 && choice.most <= UnionMost

  /** Keep the cache format even when a key tile is too large to share between query heads. */
  private[cuda] def chosenEntry(shared: Boolean, packed: Boolean, exact: Boolean): String =
    if shared then
      if packed then "attend_heads_q8" else if exact then "attend_heads_f32" else "attend_heads_vec"
    else if packed then "attend_chosen_q8" else if exact then "attend_chosen_f32" else "attend_chosen_f16"

  /** Padded key rows per tile in attend_heads_vec. */
  private[cuda] inline val ChosenTile = 32

  /** Whether the shared-key kernels (`attend_heads_vec`, `attend_heads_f32`,
    * `attend_heads_q8`) can take heads of this shape. Their shared memory (the queries of a key
    * head, 32 padded rows of keys and their weights) must fit in the 48 KB a block has without
    * asking for more; they need a thread per value of a head, and heads read four values at a time.
    */
  private[cuda] def sharesKeys(heads: Int, kvHeads: Int, headDim: Int): Boolean =
    val group = heads / kvHeads
    val bytes = 4L * (group * headDim + ChosenTile * (headDim + 4) + group * ChosenTile + 3 * group) + 4 * ChosenTile
    heads % kvHeads == 0 && headDim % 4 == 0 && headDim <= Kernels.MaxBlockThreads && bytes <= 48L * 1024
