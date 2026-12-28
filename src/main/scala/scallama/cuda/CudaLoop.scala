package scallama.cuda

import scallama.Sizes.aligned
import scallama.backend.{Activation, ExpertRouting, LoopControl, LoopFusion, LoopGate, LoopHeard, LoopOps, LoopQkv, OwnTaps, RelativeHeads, Span, Within}
import scallama.backend.LoopFusion.{Done, RunSteps}
import scallama.cuda.CudaBackend.{DevBuf, DevKv, DevWeight}
import scallama.gguf.GgmlType
import Kernels.{blocks, MaxGridY, Warp}
import scala.collection.mutable

/** The operations of a looped model on the device (`loop.cu`), the same ones that
  * `backend/CpuLoop.scala` computes on the processor. The three products of a gate belong to
  * the `backend`. `exact` says whether its caches hold float32 rows where they would otherwise
  * hold float16; `packed` says whether they hold 8-bit rows, which these layers do not read.
  */
private[cuda] final class CudaLoop(
    driver: Driver, memory: DeviceMemory, kernels: Kernels, caches: CacheStorage, products: Products,
    mixtures: () => ExpertFfn, backend: CudaBackend, exact: Boolean, packed: => Boolean,
) extends LoopOps[DevBuf, DevWeight, Recurrent.State, DevKv, DevExperts]:
  import CudaLoop.{AttendRun, AttendThreads, ClipWarps, ConvRun, CtrlMaxRows, CtrlMaxShared, LoopRun, MaxHeadDim, MaxRegNormDim, MixThreads, MixQueries, MixStates, plane}
  // At startup the file for a looped model is loaded (`DenseEntries.layers`).
  private val module = kernels.load(Kernels.looping(kernels.wideInputs))
  private def k(name: String) = module.kernel(name)
  private def kRows(stem: String) = CudaLoop.ctrlRows.map(n => k(s"${stem}_n$n"))
  private val (mixing, mixPair, mixNormQ, normQ3) = (k("loop_mix"), k("loop_mix_pair"), k("loop_mix_norm_quant"), k("loop_norm_quant_3"))
  private val (moving, moving3, pairing, gating)  = (k("loop_move"), k("loop_move_3"), k("loop_pair"), k("loop_gate"))
  private val (ctrlDown1, ctrlDown3, ctrlUp1, ctrlUp3) = (kRows("loop_ctrl_down_1"), kRows("loop_ctrl_down_3"), kRows("loop_ctrl_up_1"), kRows("loop_ctrl_up_3"))
  private val (clipping, conv, keeping, keepPair, keepOne) = (k("loop_clip"), k("loop_conv"), k("loop_conv_keep"), k("loop_conv_keep_pair"), k("loop_conv_keep_one"))
  private val (convRes, gateQuant) = (k("loop_conv_residual"), k("loop_gate_quant"))
  private val routerF32 = kRows("loop_router_f32")
  private val prepQkv   = k(if exact then "loop_prepare_qkv_f32" else "loop_prepare_qkv_f16")
  private val attending = k(if exact then "loop_attend_f32" else "loop_attend_f16")
  private val runTable  = DeviceRows[LoopRun](driver, memory.scratch(cached = true), CudaLoop.RunWords)
  private val convTable = DeviceRows[ConvRun](driver, memory.scratch(cached = true), 2)
  private val attendTable = DeviceRows[AttendRun](driver, memory.scratch(cached = true), LoopAttention.RunWords)
  private val qScratch  = memory.scratch(replace = true)

  private def ctrlSlot(n: Int): Int = if n == 1 then 0 else if n <= CudaLoop.CtrlMiddleRows then 1 else 2
  private def isPlainGate(gate: LoopGate[DevWeight]): Boolean =
    gate.down.tpe == GgmlType.F32 && gate.gain.tpe == GgmlType.F32 && gate.forget.tpe == GgmlType.F32
  private def routerScore(x: DevPtr, n: Int, w: DevWeight, scores: DevPtr): Unit =
    if w.tpe == GgmlType.F32 && n <= CtrlMaxRows && !products.independentRows then
      routerF32(ctrlSlot(n)).launch(w.rows, 1, 256)(w.ptr, x, scores, n, w.rows, w.cols)
    else products.router(x, n, w, scores)

  /** Allocates `count` contiguous quantized input slices of `n` rows of width `dim`. */
  private def quantBlock(count: Int, n: Int, dim: Int): (DevPtr, DevPtr, DevPtr, IndexedSeq[Products.Quantized]) =
    val perCodes  = n.toLong * dim * kernels.codeBytes
    val perScales = n.toLong * (dim / Warp) * 4L
    val codesBytes  = aligned(count.toLong * perCodes, 256L)
    val scalesBytes = aligned(count.toLong * perScales, 256L)
    val base = qScratch(codesBytes + 2L * scalesBytes)
    val (xq, xd, xs) = (base, base + codesBytes, base + codesBytes + scalesBytes)
    val slices = IndexedSeq.tabulate(count)(q => Products.Quantized(xq + q * perCodes, xd + q * perScales, xs + q * perScales))
    (xq, xd, xs, slices)

  private def canFuseNormQuant(n: Int, dim: Int): Boolean =
    n > 0 && n <= MaxGridY && dim > 0 && dim % Warp == 0 && dim <= MaxRegNormDim

  // Scratch for a gate: the row and its message side by side, the small product, and the two factors.
  private val Seq(both, low, gain, forget) = Seq.fill(4)(memory.scratch())

  private def floats(scratch: memory.Scratch, n: Long): DevBuf = DevBuf(scratch(n * 4L))
  private def plain(weights: DevWeight*): Unit =
    require(weights.forall(_.tpe == GgmlType.F32), "the queries, factors, taps and weights by distance of a looped model must be F32")

  override def mostBlocks: Int = MixStates - 1

  /** Threads of a block that reads one vector of a row. */
  private def threads(dim: Int): Int = if dim <= 256 then blocks(dim, Warp) * Warp else 256

  def mix(saved: Within[DevBuf], count: Int, cur: Within[DevBuf], n: Int, dim: Int, queries: DevWeight, outs: Seq[DevBuf]): Unit =
    plain(queries)
    require(queries.cols == dim && queries.rows == outs.length, s"${queries.rows} queries of ${queries.cols} for ${outs.length} mixes of $dim")
    require(count >= 0 && count < MixStates && outs.nonEmpty && outs.length <= MixQueries, s"a mix of $count blocks for ${outs.length} queries")
    if n > 0 then
      val to = outs.map(_.ptr).padTo(MixQueries, DevPtr.Null)
      for first <- 0 until n by MaxGridY do
        val chunk = Math.min(MaxGridY, n - first)
        mixing.launch(outs.length, chunk, MixThreads)(
          saved.rows.ptr.floats(first.toLong * saved.stride), saved.stride, saved.at, count,
          cur.rows.ptr.floats(first.toLong * cur.stride), cur.stride, cur.at, queries.ptr, outs.length,
          to(0).floats(first.toLong * dim), if to(1) == DevPtr.Null then DevPtr.Null else to(1).floats(first.toLong * dim),
          if to(2) == DevPtr.Null then DevPtr.Null else to(2).floats(first.toLong * dim),
          if to(3) == DevPtr.Null then DevPtr.Null else to(3).floats(first.toLong * dim), dim,
        )

  def move(from: Within[DevBuf], to: Within[DevBuf], n: Int, dim: Int): Unit =
    val elems = n.toLong * dim
    if elems > 0 then moving.launch(blocks(elems, 256), 1, 256)(from.rows.ptr, from.stride, from.at, to.rows.ptr, to.stride, to.at, elems, dim)

  override def moveThree(f0: Within[DevBuf], t0: Within[DevBuf], f1: Within[DevBuf], t1: Within[DevBuf], f2: Within[DevBuf], t2: Within[DevBuf], n: Int, dim: Int): Unit =
    val elems = n.toLong * dim
    if elems > 0 then moving3.launch(blocks(elems, 256), 1, 256)(
      f0.rows.ptr, f0.stride, f0.at, t0.rows.ptr, t0.stride, t0.at,
      f1.rows.ptr, f1.stride, f1.at, t1.rows.ptr, t1.stride, t1.at,
      f2.rows.ptr, f2.stride, f2.at, t2.rows.ptr, t2.stride, t2.at, elems, dim,
    )

  def control(cur: DevBuf, message: DevBuf, n: Int, dim: Int, gate: LoopGate[DevWeight], out: DevBuf): Unit =
    if n > 0 then
      val rank = gate.down.rows
      val shared = n.toLong * rank * 4L
      if n <= CtrlMaxRows && isPlainGate(gate) && shared <= CtrlMaxShared then
        val small = floats(low, n.toLong * rank)
        val slot = ctrlSlot(n)
        ctrlDown1(slot).launch(rank, 1, 256)(cur.ptr, message.ptr, gate.down.ptr, small.ptr, n, dim, rank)
        ctrlUp1(slot).launch(blocks(dim, 8), 1, 128, shared = shared.toInt)(cur.ptr, message.ptr, small.ptr, gate.gain.ptr, gate.forget.ptr, out.ptr, n, dim, rank)
      else
        val elems = n.toLong * dim
        val (sides, small) = (floats(both, 2 * elems), floats(low, n.toLong * rank))
        val (gains, forgets) = (floats(gain, elems), floats(forget, elems))
        pairing.launch(2 * n, 1, threads(dim))(cur.ptr, message.ptr, sides.ptr, dim)
        backend.matmul(sides, n)(gate.down -> small)
        backend.matmul(small, n)(gate.gain -> gains, gate.forget -> forgets)
        gating.launch(blocks(elems, 256), 1, 256)(cur.ptr, message.ptr, gains.ptr, forgets.ptr, out.ptr, elems)

  override def controls(curs: IndexedSeq[DevBuf], messages: IndexedSeq[DevBuf], n: Int, dim: Int, gates: IndexedSeq[LoopGate[DevWeight]], outs: IndexedSeq[DevBuf]): Unit =
    if n > 0 then
      val rank = gates.head.down.rows
      val shared = 3L * n * rank * 4L
      val fused = gates.length == 3 && n <= CtrlMaxRows && shared <= CtrlMaxShared &&
        gates.forall(g => isPlainGate(g) && g.down.rows == rank) &&
        messages.forall(m => !outs.exists(_.ptr == m.ptr))
      if fused then
        val small = floats(low, 3L * n * rank)
        val slot = ctrlSlot(n)
        val (g0, g1, g2) = (gates(0), gates(1), gates(2))
        ctrlDown3(slot).launch(3 * rank, 1, 256)(
          curs(0).ptr, messages(0).ptr, g0.down.ptr, curs(1).ptr, messages(1).ptr, g1.down.ptr,
          curs(2).ptr, messages(2).ptr, g2.down.ptr, small.ptr, n, dim, rank)
        ctrlUp3(slot).launch(blocks(dim, 8), 1, 128, shared = shared.toInt)(
          curs(0).ptr, curs(1).ptr, curs(2).ptr, messages(0).ptr, messages(1).ptr, messages(2).ptr, small.ptr,
          g0.gain.ptr, g1.gain.ptr, g2.gain.ptr, g0.forget.ptr, g1.forget.ptr, g2.forget.ptr,
          outs(0).ptr, outs(1).ptr, outs(2).ptr, n, dim, rank)
      else super.controls(curs, messages, n, dim, gates, outs)

  def clip(x: DevBuf, n: Int, heads: Int, width: Int, scale: Option[DevWeight], threshold: Float): Unit =
    plain(scale.toSeq*)
    require(scale.forall(s => s.rows.toLong * s.cols == heads.toLong * width), s"factors for other vectors than $heads of $width")
    val vectors = n.toLong * heads
    if vectors > 0 then
      clipping.launch(blocks(vectors, ClipWarps), 1, ClipWarps * Warp)(x.ptr, scale.fold(DevPtr.Null)(_.ptr), vectors, heads, width, threshold)

  def convolve(x: DevBuf, runs: Seq[(Recurrent.State, Span)], slot: Int, offset: Int, channels: Int, taps: DevWeight, kernel: Int, own: Option[OwnTaps[DevBuf]],
      out: DevBuf): Unit =
    plain(taps)
    require(out.ptr != x.ptr, "a convolution writes to another buffer than it reads")
    require(kernel > 0 && taps.rows.toLong * taps.cols == channels.toLong * kernel, s"taps of ${taps.rows} × ${taps.cols} for $channels channels and $kernel taps")
    val past  = kernel - 1
    val scale = (1.0 / Math.sqrt((if own.isDefined then 2.0 else 1.0) * kernel + 1.0)).toFloat
    for (state, span) <- runs if span.n > 0 do
      require((offset.toLong + channels) * past * 4L <= state.inputBytes, s"${offset + channels} channels of $past rows in a memory of ${state.inputBytes} bytes a layer")
      require(state.after.forall(k => k.rows > 0 && k.rows <= span.n && k.state.inputBytes == state.inputBytes), "a stretch keeps states after rows of its own, in memories like its own")
      def part(of: Recurrent.State) = of.inputs + slot * of.inputBytes + offset.toLong * past * 4L
      val kept = part(state)
      for first <- 0 until span.n by MaxGridY do
        conv.launch(blocks(channels, 256), Math.min(MaxGridY, span.n - first), 256)(
          x.ptr, out.ptr, kept, taps.ptr, own.fold(DevPtr.Null)(_.values.ptr), span.row0, first, channels, kernel, own.fold(1)(_.headDim), scale)
      if past > 0 then
        // States the sequence can return to behind some rows (a mark, failed proposals),
        // read from memory before it moves on.
        for after <- state.after do keeping.launch(blocks(channels, 256), 1, 256)(x.ptr, kept, part(after.state), span.row0, after.rows, channels, kernel)
        // The span that continues this one reads what this one leaves, also in the same pass.
        keeping.launch(blocks(channels, 256), 1, 256)(x.ptr, kept, kept, span.row0, span.n, channels, kernel)

  override def prepareQkv(
      q: DevBuf, relative: DevBuf, k: DevBuf, v: DevBuf, n: Int, shape: LoopQkv[DevWeight],
      keyOwn: Option[OwnTaps[DevBuf]], valueOwn: Option[OwnTaps[DevBuf]],
      slot: Int, kvRuns: Seq[(DevKv, Span)], memories: Seq[(Recurrent.State, Span)],
  ): LoopFusion =
    import shape.{headDim, heads, kTaps, kernel, kvHeads, normEps, qClip, qkThreshold, relative as relWidth, relativeClip, relativeThreshold, vTaps}
    val kvDim = kvHeads * headDim
    val past  = kernel - 1
    val eligible = n > 0 && n <= MaxGridY && !packed && kernel > 0 && kernel < 128 &&
      slot >= 0 && slot < 65536 && heads < 65536 && kvHeads < 65536 &&
      headDim <= MaxHeadDim && relWidth <= MaxHeadDim &&
      memories.length == kvRuns.length && memories.nonEmpty &&
      kvRuns.head._2.row0 == 0 &&
      kvRuns.indices.forall(i => kvRuns(i)._2 == memories(i)._2) &&
      kvRuns.zip(kvRuns.drop(1)).forall((a, b) => a._2.row0 + a._2.n == b._2.row0) &&
      kvRuns.map(_._2.n).sum == n &&
      memories.distinctBy(_._1.inputs).size == memories.size &&
      kvRuns.distinctBy(_._1.k).size == kvRuns.size &&
      kvRuns.forall((cache, _) => cache.paging.isEmpty && cache.layout.layers(slot).width == kvDim) &&
      kvRuns.forall(_._1.layout.layers.length == kvRuns.head._1.layout.layers.length) &&
      memories.forall(_._1.inputBytes == memories.head._1.inputBytes) &&
      memories.forall { case (m, span) =>
        2L * kvDim * past * 4L <= m.inputBytes &&
          m.after.forall(a => a.rows > 0 && a.rows <= span.n && a.state.inputBytes == m.inputBytes)
      } &&
      Seq(qClip, relativeClip, kTaps, vTaps).forall(_.tpe == GgmlType.F32)
    if !eligible then RunSteps
    else
      for (cache, span) <- kvRuns do
        caches.arrived(cache, slot)
        cache.layout.checkRange(span.pos0, span.n)
        cache.writing(cache.layout.layers(slot), span.pos0 + span.n)
      val basePos0 = kvRuns.head._2.pos0
      val runs = kvRuns.indices.map { i =>
        val (cache, span) = kvRuns(i)
        LoopRun(memories(i)._1.inputs, cache, span.row0, span.n, span.pos0 - basePos0)
      }
      // The spans of every visit lie in one table, with a visit's spans behind those of the visit before it.
      // Where a visit's keys and values lie and how many positions it holds are its own: a ring's or all positions.
      // The table stays as it is from one token to the next.
      val visits   = kvRuns.head._1.layout.layers.length
      val table    = runTable.all(runs, visits)(all => Iterator.range(0, visits).flatMap(visit => all.iterator.flatMap(_.words(visit)))) +
        slot.toLong * runs.length * CudaLoop.RunBytes
      val inputsAt = slot.toLong * memories.head._1.inputBytes
      val fuseKeep = past > 0 && memories.forall { case (m, span) => span.n == 1 && m.after.isEmpty }
      val slotFlags   = slot | (kernel << 16) | ((if fuseKeep then 1 else 0) << 24)
      val headsPacked = heads | (kvHeads << 16)
      val dimsPacked  = headDim | (relWidth << 16)
      prepQkv.launch(2 * heads + 2 * kvHeads, n, Warp)(
        q.ptr, relative.ptr, k.ptr, v.ptr, qClip.ptr, relativeClip.ptr, kTaps.ptr, vTaps.ptr,
        keyOwn.fold(DevPtr.Null)(_.values.ptr), valueOwn.fold(DevPtr.Null)(_.values.ptr),
        table, inputsAt, basePos0, slotFlags, headsPacked, dimsPacked, runs.length, qkThreshold, relativeThreshold, normEps,
      )
      if past > 0 && !fuseKeep then
        if memories.forall(_._1.after.isEmpty) then
          keepPair.launch(blocks(kvDim, 256), 2 * runs.length, 256)(k.ptr, v.ptr, table, inputsAt, kvDim, kernel)
        else
          for (state, span) <- memories if span.n > 0 do
            def part(of: Recurrent.State, offset: Int) = of.inputs + slot * of.inputBytes + offset.toLong * past * 4L
            val (keptK, keptV) = (part(state, 0), part(state, kvDim))
            for after <- state.after do
              keeping.launch(blocks(kvDim, 256), 1, 256)(k.ptr, keptK, part(after.state, 0), span.row0, after.rows, kvDim, kernel)
              keeping.launch(blocks(kvDim, 256), 1, 256)(v.ptr, keptV, part(after.state, kvDim), span.row0, after.rows, kvDim, kernel)
            keeping.launch(blocks(kvDim, 256), 1, 256)(k.ptr, keptK, keptK, span.row0, span.n, kvDim, kernel)
            keeping.launch(blocks(kvDim, 256), 1, 256)(v.ptr, keptV, keptV, span.row0, span.n, kvDim, kernel)
      Done

  override def convolveResidual(
      x: DevBuf, runs: Seq[(Recurrent.State, Span)], slot: Int, offset: Int, channels: Int, taps: DevWeight, kernel: Int,
      residual: DevBuf, saveTo: Option[Within[DevBuf]],
  ): LoopFusion =
    val past = kernel - 1
    val totalRows = runs.map(_._2.n).sum
    val eligible = totalRows > 0 && totalRows <= MaxGridY && kernel > 0 && taps.tpe == GgmlType.F32 &&
      taps.rows.toLong * taps.cols == channels.toLong * kernel &&
      x.ptr != residual.ptr && saveTo.forall(_.rows.ptr != x.ptr) &&
      runs.head._2.row0 == 0 &&
      runs.zip(runs.drop(1)).forall((a, b) => a._2.row0 + a._2.n == b._2.row0) &&
      runs.distinctBy(_._1.inputs).size == runs.size &&
      runs.forall(_._1.inputBytes == runs.head._1.inputBytes) &&
      runs.forall { case (m, span) =>
        (offset.toLong + channels) * past * 4L <= m.inputBytes &&
          m.after.forall(a => a.rows > 0 && a.rows <= span.n && a.state.inputBytes == m.inputBytes)
      }
    if !eligible then RunSteps
    else
      val table    = convTable(runs.map { case (m, span) => ConvRun(m.inputs, span.row0, span.n) })(_.words)
      val inputsAt = slot.toLong * runs.head._1.inputBytes
      val fuseKeep = past > 0 && runs.forall { case (m, span) => span.n == 1 && m.after.isEmpty }
      val (savePtr, saveStride, saveAt) = saveTo.fold((DevPtr.Null, 0, 0))(s => (s.rows.ptr, s.stride, s.at))
      convRes.launch(blocks(channels, 256), totalRows, 256)(
        x.ptr, residual.ptr, savePtr, saveStride, saveAt, table, runs.length, inputsAt, offset, taps.ptr, channels, kernel, if fuseKeep then 1 else 0)
      if past > 0 && !fuseKeep then
        if runs.forall(_._1.after.isEmpty) then
          keepOne.launch(blocks(channels, 256), runs.length, 256)(x.ptr, table, inputsAt, offset, channels, kernel)
        else
          for (state, span) <- runs if span.n > 0 do
            def part(of: Recurrent.State) = of.inputs + slot * of.inputBytes + offset.toLong * past * 4L
            val kept = part(state)
            for after <- state.after do keeping.launch(blocks(channels, 256), 1, 256)(x.ptr, kept, part(after.state), span.row0, after.rows, channels, kernel)
            keeping.launch(blocks(channels, 256), 1, 256)(x.ptr, kept, kept, span.row0, span.n, channels, kernel)
      Done

  override def gateMatmul(x: DevBuf, gate: DevBuf, n: Int, dim: Int, weight: DevWeight, out: DevBuf): LoopFusion =
    if n <= 0 then Done
    else products.integer(n, Seq(weight -> out.ptr)) match
      case Some(multiply) if dim % Warp == 0 && n <= MaxGridY =>
        val input = products.quantized(n, dim)
        gateQuant.launch(blocks(dim / Warp, Kernels.RowsPerBlock), n, Kernels.RowsPerBlock * Warp)(
          x.ptr, gate.ptr, input.values, input.scales, input.sums, dim)
        multiply(input)
        Done
      case _ => RunSteps

  private def alignedWithin(w: Within[DevBuf], dim: Int): Boolean =
    (w.stride & 3) == 0 && (w.at & 3) == 0 && (w.rows.ptr.address & 15) == 0

  override def enterProject(
      saved: Within[DevBuf], count: Int, cur: Within[DevBuf], n: Int, dim: Int, eps: Float,
      inputQueries: Option[DevWeight], gains: IndexedSeq[DevWeight], inputs: IndexedSeq[DevBuf],
      heard: Option[LoopHeard[DevBuf, DevWeight]], groups: IndexedSeq[Seq[(DevWeight, DevBuf)]],
  ): LoopFusion =
    if n <= 0 then Done
    else if inputQueries.isEmpty then
      if heard.isEmpty && groups.length == 1 && gains.length == 1 && cur.at == 0 && cur.stride == dim then
        backend.normalizedMatmul(cur.rows, gains(0), n, dim, eps, inputs(0))(groups(0)*)
        Done
      else RunSteps
    else
      val queries = inputQueries.get
      val intRuns = groups.map(g => products.integer(n, g.map((w, b) => w -> b.ptr)))
      val canQuant = canFuseNormQuant(n, dim) && intRuns.forall(_.isDefined) && gains.forall(g => g.tpe == GgmlType.F32 && (g.ptr.address & 15) == 0)
      if !canQuant then RunSteps
      else heard match
        case None =>
          val ok = queries.tpe == GgmlType.F32 && (queries.ptr.address & 15) == 0 && queries.rows == groups.length &&
            count >= 0 && count < MixStates && (count == 0 || alignedWithin(saved, dim)) && alignedWithin(cur, dim)
          if !ok then RunSteps
          else
            val (xq, xd, xs, slices) = quantBlock(groups.length, n, dim)
            val g0 = gains(0).ptr
            val g1 = gains(1 % gains.length).ptr
            val g2 = gains(2 % gains.length).ptr
            mixNormQ.launch(groups.length, n, MixThreads)(
              saved.rows.ptr, saved.stride, saved.at, count, cur.rows.ptr, cur.stride, cur.at, queries.ptr,
              g0, g1, g2, DevPtr.Null, xq, xd, xs, n, dim, eps)
            def runGroups(): Unit = for j <- groups.indices do intRuns(j).get(slices(j))
            if n <= Kernels.MaxRowsPerPass then driver.parallel(runGroups()) else runGroups()
            Done
        case Some(h) =>
          val sameState = h.blocks.rows.ptr == saved.rows.ptr && h.end.rows.ptr == saved.rows.ptr &&
            h.blocks.stride == saved.stride && h.end.stride == saved.stride && cur.at == 0 && cur.stride == dim
          val inpCount = queries.rows
          val ok = sameState && groups.length == 3 && h.messages.length >= 4 && h.gates.length >= 3 && inputs.length >= 3 &&
            (inpCount == 1 || inpCount == 3) && count >= 0 && count < MixStates && h.count >= 0 && h.count < MixStates &&
            queries.tpe == GgmlType.F32 && h.queries.tpe == GgmlType.F32 && inputs.take(3).forall(b => (b.ptr.address & 15) == 0)
          if !ok then RunSteps
          else
            mixPair.launch(4 + inpCount, n, MixThreads)(
              saved.rows.ptr, saved.stride, saved.at, count, cur.rows.ptr,
              h.blocks.at, h.count, h.end.at, h.queries.ptr, queries.ptr,
              h.messages(0).ptr, h.messages(1).ptr, h.messages(2).ptr, h.messages(3).ptr,
              inputs(0).ptr, inputs(1).ptr, inputs(2).ptr, dim)
            val curs = IndexedSeq.tabulate(3)(j => inputs(j % inpCount))
            controls(curs, h.messages.take(3), n, dim, h.gates.take(3), inputs.take(3))
            val (xq, xd, xs, slices) = quantBlock(3, n, dim)
            normQ3.launch(3, n, MixThreads)(
              inputs(0).ptr, inputs(1).ptr, inputs(2).ptr, gains(0).ptr, gains(1 % gains.length).ptr, gains(2 % gains.length).ptr,
              xq, xd, xs, n, dim, eps)
            def runGroups(): Unit = for j <- 0 until 3 do intRuns(j).get(slices(j))
            if n <= Kernels.MaxRowsPerPass then driver.parallel(runGroups()) else runGroups()
            Done

  override def feedForward(
      saved: Within[DevBuf], count: Int, cur: Within[DevBuf], n: Int, dim: Int, eps: Float,
      query: DevWeight, gain: DevWeight, fed: DevBuf, ctrl: Option[LoopControl[DevBuf, DevWeight]],
      router: DevWeight, experts: DevExperts, used: Int, activation: Activation, routing: ExpertRouting, out: DevBuf,
  ): LoopFusion =
    backend.requireCompiled(activation)
    if n <= 0 then Done
    else if !canFuseNormQuant(n, dim) || gain.tpe != GgmlType.F32 || query.tpe != GgmlType.F32 ||
        (fed.ptr.address & 15) != 0 || (gain.ptr.address & 15) != 0 || experts.dim != dim then RunSteps
    else ctrl match
      case None =>
        val ok = count >= 0 && count < MixStates && query.rows == 1 && (query.ptr.address & 15) == 0 &&
          (count == 0 || alignedWithin(saved, dim)) && alignedWithin(cur, dim)
        if !ok then RunSteps
        else
          val prepared = mixtures().prepared(fed.ptr, n, router, experts, used, activation, routing, out.ptr, score = routerScore) { rows =>
            mixNormQ.launch(1, n, MixThreads)(
              saved.rows.ptr, saved.stride, saved.at, count, cur.rows.ptr, cur.stride, cur.at, query.ptr,
              gain.ptr, gain.ptr, gain.ptr, fed.ptr, rows.values, rows.scales, rows.sums, n, dim, eps)
          }
          if prepared then Done else RunSteps
      case Some(lc) =>
        val ok = count >= 0 && count < MixStates && query.rows == 1
        if !ok then RunSteps
        else
          val prepared = mixtures().prepared(fed.ptr, n, router, experts, used, activation, routing, out.ptr, score = routerScore) { rows =>
            mix(saved, count, cur, n, dim, query, Seq(fed))
            control(fed, lc.message, n, dim, lc.gate, fed)
            kernels.normQuantizeKeep.launch(1, n, 256)(fed.ptr, gain.ptr, fed.ptr, rows.values, rows.scales, rows.sums, dim, eps)
          }
          if prepared then Done else RunSteps

  def attend(q: DevBuf, relative: DevBuf, sinks: DevBuf, runs: Seq[(DevKv, Span)], layer: Int, shape: RelativeHeads, bias: DevWeight, out: DevBuf): Unit =
    import shape.{extent, headDim, heads, kvHeads, window}
    plain(bias)
    require(bias.rows >= extent && bias.cols == shape.relative, s"weights of ${bias.rows} distances of ${bias.cols} for $shape")
    require(headDim <= Kernels.MaxBlockThreads, s"attention needs one thread per value of a head of width $headDim")
    require(!packed, "the card reads a looped layer's keys from a cache of floats or halves")
    val (floor, alpha) = shape.growth.fold((1f, 0f))(g => (g.floor.toFloat, g.alpha))
    val perBlock = Math.max(AttendThreads, blocks(headDim, Warp) * Warp)
    val live     = runs.filter(_._2.n > 0)
    live.foreach((cache, _) => require(cache.paging.isEmpty, "the card reads a looped layer's keys from a cache of its own"))
    attentionOf(shape) match
      case Some(attention) =>
        // Requests that write together have a few rows each, and those rows share one launch. The spans of every
        // visit lie in one table, as they do in `prepareQkv`, and stay as they are from one token to the next.
        val few      = live.filter((_, span) => attention.few(span.n))
        val visits   = few.headOption.fold(0)(_._1.layout.layers.length)
        val width    = few.headOption.fold(0)(pair => plane(pair._1, layer).width)
        val together = few.sizeIs > 1 && few.sizeIs <= LoopAttention.MaxRuns && kvHeads < 65536 &&
          few.forall((c, _) => c.layout.layers.length == visits && plane(c, layer).width == width)
        if together then
          val pos0   = few.head._2.pos0
          val rows   = few.map((cache, span) => AttendRun(cache, span.row0, span.n, span.pos0 - pos0))
          val table  = attendTable.all(rows, visits)(all => Iterator.range(0, visits).flatMap(visit => all.iterator.flatMap(_.words(visit)))) +
            layer.toLong * rows.length * LoopAttention.RunBytes
          attention.together(q.ptr, relative.ptr, sinks.ptr, out.ptr, few.map(_._2), table, pos0, width, shape, bias.ptr)
        for (cache, span) <- live if !together || !attention.few(span.n) do
          attention(q.ptr, relative.ptr, sinks.ptr, out.ptr, span, plane(cache, layer), shape, bias.ptr)
      case None =>
        for (cache, span) <- live; first <- 0 until span.n by MaxGridY do
          val at = plane(cache, layer)
          attending.launch(heads, Math.min(MaxGridY, span.n - first), perBlock)(
            q.ptr, relative.ptr, sinks.ptr, at.keys, at.values, bias.ptr, out.ptr, span.row0 + first, span.pos0 + first, heads, kvHeads, headDim, shape.relative,
            extent, window, at.capacity, at.width, floor, alpha)

  // Attention on a cache of halves, where `loop_attend.cu` is compiled for a layer's heads. Its counters are
  // allocated once per model load; the kernels for a head shape are created with the first layer that has it.
  private val counters  = if exact then DevPtr.Null else LoopAttention.counters(memory, kernels.driver)
  private val attention = mutable.Map.empty[LoopAttention.Heads, LoopAttention]
  private def attentionOf(shape: RelativeHeads): Option[LoopAttention] =
    Option.unless(exact)(shape).flatMap(s => LoopAttention.Heads.of(s.heads, s.kvHeads, s.headDim, s.relative))
      .map(heads => attention.getOrElseUpdate(heads, LoopAttention(memory, kernels, heads, counters)))

private[cuda] object CudaLoop:
  /** The most states a row mixes (MIX_STATES) and the number of output pointers in loop_mix. */
  val MixStates  = 8
  val MixQueries = 4
  /** Vectors a block of `loop_clip` shortens, a warp each. */
  private val ClipWarps = 8
  /** Threads of a block of `loop_attend` when a head is no wider than the block. */
  private val AttendThreads = 256
  /** Row counts compiled for the fused gates and router in loop.cu. */
  private inline val CtrlMiddleRows = 4
  private inline val CtrlMaxRows = 8
  def ctrlRows: IArray[Int] = IArray(1, CtrlMiddleRows, CtrlMaxRows)
  // Stay within the default 48 KiB of dynamic shared memory.
  private val CtrlMaxShared = 48 * 1024
  /** Widest head or relative vector `loop_prepare_qkv` keeps in one warp's registers (8 floats/lane). */
  val MaxHeadDim = 8 * Warp
  /** One partial per warp in loop.cu, with room for sixteen warps. Each thread keeps
    * MIX_REG_CHUNKS vectors of four components in registers in the fused normalization.
    */
  inline val MixThreads = 512
  inline val MaxRegNormDim = 3 * 4 * MixThreads

  /** One sequence's span for `loop_conv_residual` and `loop_conv_keep_one`: matches
    * `struct ConvRun` in `loop.cu`.
    */
  private final case class ConvRun(inputs: DevPtr, row0: Int, n: Int):
    def words: Iterator[Long] = Iterator(inputs.address, (row0.toLong & 0xffffffffL) | (n.toLong << 32))

  /** One sequence's span for `loop_prepare_qkv` and `loop_conv_keep_pair`. */
  private final case class LoopRun(inputs: DevPtr, cache: DevKv, row0: Int, n: Int, deltaPos: Int):
    /** The fields of `struct LoopRun` in `loop.cu` for visit `visit`: each visit has its own
    * planes, so there is no stride from one layer to the next.
    */
    def words(visit: Int): Iterator[Long] = Iterator(
      inputs.address, (cache.k + cache.offsets(visit)).address, (cache.v + cache.offsets(visit)).address,
      (row0.toLong & 0xffffffffL) | (n.toLong << 32),
      (deltaPos.toLong & 0xffffffffL) | (cache.layout.layers(visit).capacity.toLong << 32),
      0L,
    )
  /** Three addresses, two pairs of 32-bit fields and the layer stride in LoopRun. */
  inline val RunWords = 6
  inline val RunBytes = RunWords * 8L

  /** The keys and values that `cache` has of visit `visit`. */
  private def plane(cache: DevKv, visit: Int): LoopAttention.Plane =
    val kept = cache.layout.layers(visit)
    LoopAttention.Plane(cache.k + cache.offsets(visit), cache.v + cache.offsets(visit), kept.width, kept.capacity)

  /** One sequence's span for `LoopAttention.together`. */
  private final case class AttendRun(cache: DevKv, row0: Int, n: Int, deltaPos: Int):
    def words(visit: Int): Iterator[Long] = LoopAttention.run(plane(cache, visit), row0, n, deltaPos)
