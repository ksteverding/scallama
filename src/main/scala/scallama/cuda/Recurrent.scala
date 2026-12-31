package scallama.cuda

import scallama.Sizes.aligned
import scallama.backend.{Closing, DeltaShape, KeptAfter, MambaShape, MambaWeights, MemoryFault, MemorySize, Span}
import Kernels.{blocks, DeltaLanes, MaxGridY, Warp}

/** The layers that keep a memory of a sequence, on the device (`recurrent.cu`). Linear attention
  * by the gated delta rule (`Backend.deltaNet`) takes four launches, and LFM's short convolution
  * (`Backend.shortConv`) takes two. Independent sequences share these launches.
  */
private final class Recurrent(driver: Driver, memory: DeviceMemory, kernels: Kernels):
  import Recurrent.*

  import DenseWorkspace.Operand.*
  private val mixedRows    = kernels.operand(DeltaMix, replace = true) // queries, keys and values after the convolution
  private val chunkScratch = kernels.operand(DeltaChunks, replace = true) // chunked WY workspace (W, U, A, decays), capped at ChunkBudgetBytes
  private val snapshot     = memory.scratch(replace = true)
  // Reserve before recording the first step. A memory shortage can take the space back
  // until launch (freeing it cancels the prediction), or after a miss was undone.
  memory.onShortageFirst(() => snapshot.capacity > 0 && driver.reclaimSnapshot() && { snapshot.discard(); true })
  private val allRowsRoom = kernels.workspace.fold[DeviceMemory#Scratch](memory.scratch(cached = true))(_(DeltaRows))
  private val allRows = DeviceRows[Run](driver, allRowsRoom, 4)
  // A mixed pass uses both tables at every recurrent layer.
  private val shortRows = DeviceRows[Run](driver, kernels.workspace.fold[DeviceMemory#Scratch](memory.scratch(cached = true))(_(DeltaShort)), 4)
  private lazy val nemo = NemoDelta(kernels, memory)
  private lazy val mambaRule = CudaMamba(kernels)

  private[cuda] def table(runs: Seq[Run]): DevPtr = allRows(runs)(_.words)

  /** Reserves device scratch outside `Foresight.begin` to snapshot `states` right before a graph
    * is launched early, before the host reaches it. It restores them bit-for-bit if a predicted
    * pass ever misses. The copy takes no memory that is lent to experts. Where the model's layers
    * read the table of the rows, it is written here too, because an upload within the pass would
    * end the recording.
    */
  def guarding(states: Seq[State]): Option[(() => Unit, () => Unit)] =
    val parts = states.flatMap(s => Seq(s.maps -> s.layers * s.mapBytes, s.inputs -> s.layers * s.inputBytes, s.history -> s.historyBytes).filter(_._2 > 0L))
    if parts.isEmpty then Some((() => (), () => ()))
    else
      val offsets = parts.scanLeft(0L)(_ + _._2)
      try
        if allRowsRoom.capacity > 0 then table(states.zipWithIndex.map((state, row) => Run(state, row, 1, causal = true))): Unit
        val base = memory.keepingLent(memory.sparing(snapshot(offsets.last)))
        val pairs = parts.zip(offsets).map { case ((live, bytes), off) => (live, base + off, bytes) }
        val save    = () => pairs.foreach { (live, backup, bytes) => driver.copyAsyncRaw(backup, live, bytes) }
        val restore = () => pairs.foreach { (live, backup, bytes) => driver.copy(live, backup, bytes) }
        Some((save, restore))
      catch case error if MemoryFault.allocationFailed(error) => None

  /** The state that `layers` layers remember of one sequence, cleared. */
  def state(layers: Int, size: MemorySize): State =
    val (mapBytes, inputBytes) = (size.matrices * 4L, size.window * 4L)
    // A part that a kind of layer does not have still gets an address.
    val Seq(maps, inputs) = size.devicePlanes(layers).take(2)
    val fresh = State(memory.state(maps), memory.state(inputs), mapBytes, inputBytes, layers, if size.history > 0 then memory.state(size.history * 4L) else DevPtr.Null, size.history * 4L)
    clear(fresh)
    fresh

  def clear(state: State): Unit =
    if state.mapBytes > 0 then driver.zero(state.maps, state.layers * state.mapBytes)
    if state.inputBytes > 0 then driver.zero(state.inputs, state.layers * state.inputBytes)
    if state.historyBytes > 0 then driver.zero(state.history, state.historyBytes)

  def release(state: State): Unit =
    Closing.inOrder(() => memory.release(state.maps), () => memory.release(state.inputs), () => if state.historyBytes > 0 then memory.release(state.history))

  /** Copies the state to `to`, which may have more room in each layer, as with the index of a sequence that grows. */
  def copy(from: State, to: State): Unit =
    copy(from, to, from.mapBytes, from.inputBytes)

  /** Copies the first `part` of each layer from one state to another. The two states may have room
    * for different lengths.
    */
  def copy(from: State, to: State, part: MemorySize): Unit = copy(from, to, part.matrices * 4L, part.window * 4L)

  private def copy(from: State, to: State, maps: Long, inputs: Long): Unit =
    require(from.layers == to.layers && from.historyBytes == to.historyBytes, "memories of different models")
    def plane(bytes: Long, source: DevPtr, held: Long, target: DevPtr, room: Long): Unit =
      require(bytes <= held && bytes <= room, s"$bytes bytes of a layer that keeps $held and $room")
      if bytes > 0 then
        if bytes == held && bytes == room then driver.copy(target, source, from.layers * bytes)
        else for layer <- 0 until from.layers do driver.copy(target + layer * room, source + layer * held, bytes)
    if from.historyBytes > 0 then driver.copy(to.history, from.history, from.historyBytes)
    plane(maps, from.maps, from.mapBytes, to.maps, to.mapBytes)
    plane(inputs, from.inputs, from.inputBytes, to.inputs, to.inputBytes)

  /** Copies what one layer remembers from one state to another state of the same model. */
  private def copyLayer(from: State, to: State, slot: Int): Unit =
    if from.mapBytes > 0 then driver.copy(to.maps + slot * to.mapBytes, from.maps + slot * from.mapBytes, from.mapBytes)
    if from.inputBytes > 0 then driver.copy(to.inputs + slot * to.inputBytes, from.inputs + slot * from.inputBytes, from.inputBytes)

  private def batches(runs: Seq[Run], usesMemory: Boolean): Iterator[Seq[Run]] =
    require(runs.zip(runs.drop(1)).forall((a, b) => a.row0 + a.n == b.row0), "the stretches of a pass follow each other")
    // A later range of rows on the same memory needs the updated state from the range before it.
    if usesMemory && runs.sizeIs > 1 && runs.distinctBy(run => (run.state.maps, run.state.inputs)).size != runs.size then runs.iterator.map(run => Seq(run))
    else Iterator.single(runs)

  /** The state of the first run of a batch. Its `after` says where its rows leave states next to the live one. */
  private def keeping(batch: Seq[Run]): State =
    val state = batch.head.state
    require(state.after.isEmpty || (batch.sizeIs == 1 && state.after.sizeIs <= MaxKept && state.after.forall(k => k.rows > 0 && k.rows <= batch.head.n)), "a stretch alone in its batch keeps states after one or two of its rows")
    state

  /** LFM's convolution for layer `slot` over the rows of `runs`. `bcx` is the input and `out` the
    * output; both are buffers of the whole pass.
    */
  def shortConv(bcx: DevPtr, runs: Seq[Run], slot: Int, taps: DevPtr, dim: Int, kernel: Int, out: DevPtr): Unit =
    if runs.nonEmpty && dim > 0 then
      val centred = !runs.head.causal
      require(runs.forall(_.causal != centred), "stretches read as a whole and stretches read in order in one pass")
      for batch <- batches(runs, usesMemory = !centred) do
        val first    = batch.head.row0
        val rows     = batch.map(_.n).sum
        if rows > 0 then
          val inputsAt = slot * batch.head.state.inputBytes
          val placed   = table(batch)
          val state    = keeping(batch)
          val fuseWin  = !centred && kernel > 1 && state.after.isEmpty && batch.forall(_.n == 1)
          for done <- 0 until rows by MaxGridY do
            val chunk = Math.min(MaxGridY, rows - done)
            kernels.recurrent.shortConv.launch(blocks(dim, 256), chunk, 256)(
              bcx, out, placed, batch.length, inputsAt, taps, first + done, dim, kernel, if centred then 1 else 0, if fuseWin then 1 else 0,
            )
          if !centred && kernel > 1 && !fuseWin then
            val at = state.places(_.inputs + inputsAt)
            kernels.recurrent.shortWindow.launch(blocks(dim, 256), batch.length, 256)(bcx, placed, inputsAt, dim, kernel, at.first, at.firstAt, at.second, at.secondAt)

  /** Runs the chunked WY FP16-MMA delta rule over one prompt segment, in strips bounded by `ChunkBudgetBytes`. */
  private def deltaChunked(prep: kernels.Kernel, scan: kernels.Kernel, convolved: DevPtr, beta: DevPtr, alpha: DevPtr,
      run: Run, mapsAt: Long, weights: Weights, shape: DeltaShape, out: DevPtr): Unit =
    import shape.*
    val perChunk = valueHeads.toLong * (2L * DeltaChunk * headDim * 2 + DeltaChunk * DeltaChunk * 2 + ChunkDecayBytes)
    val maxStripChunks = (ChunkBudgetBytes / perChunk).toInt.max(1)
    val maxStripRows = maxStripChunks * DeltaChunk
    for off <- 0 until run.n by maxStripRows do
      val len    = Math.min(maxStripRows, run.n - off)
      val chunks = blocks(len, DeltaChunk)
      val wuBytes = aligned(valueHeads.toLong * chunks * DeltaChunk * headDim * 2L, 256L)
      val aBytes  = aligned(valueHeads.toLong * chunks * DeltaChunk * DeltaChunk * 2L, 256L)
      val dBytes  = aligned(valueHeads.toLong * chunks * ChunkDecayBytes, 256L)
      val base    = chunkScratch(2L * wuBytes + aBytes + dBytes)
      val (wPtr, uPtr, aPtr, dPtr) = (base, base + wuBytes, base + 2L * wuBytes, base + 2L * wuBytes + aBytes)
      prep.launch(chunks, valueHeads, 128)(
        convolved, beta, alpha, weights.decayBias, weights.decayFactor, run.row0 + off, len, keyHeads, valueHeads, headDim, wPtr, uPtr, aPtr, dPtr,
      )
      scan.launch(headDim / 64, valueHeads, 256)(
        convolved, run.state.maps, mapsAt, wPtr, uPtr, aPtr, dPtr, out, run.row0 + off, len, keyHeads, valueHeads, headDim,
        beta, alpha, weights.decayBias, weights.decayFactor,
      )

  /** A check splits at each requested boundary. At a boundary, both the raw window and the state
    * matrix belong to the same prefix. The suffix advances the live state.
    */
  def mamba(rows: DevPtr, runs: Seq[Run], slot: Int, weights: MambaWeights[CudaBackend.DevWeight], shape: MambaShape, eps: Float, out: DevPtr): Unit =
    CudaMamba.check(runs, slot, weights, shape)
    def advance(batch: Seq[Run]): Unit = mambaRule.run(rows, batch, table(batch), slot, weights, shape, eps, out)
    for together <- batches(runs.filter(_.n > 0), usesMemory = true); batch <- together.grouped(MaxGridY) do
      if batch.forall(_.state.after.isEmpty) then advance(batch)
      else for run <- batch do
        val state = keeping(Seq(run))
        def part(from: Int, until: Int): Unit =
          if until > from then advance(Seq(run.copy(row0 = run.row0 + from, n = until - from)))
        val done = state.after.sortBy(_.rows).foldLeft(0) { (from, mark) =>
          part(from, mark.rows)
          copyLayer(state, mark.state, slot)
          mark.rows
        }
        part(done, run.n)

  /** Linear attention for layer `slot` over the rows of `runs`. `mixed`, `gate`, `beta` and `alpha`
    * are the inputs and `out` is the output; all are buffers of the whole pass.
    */
  def delta(mixed: DevPtr, gate: DevPtr, beta: DevPtr, alpha: DevPtr, runs: Seq[Run], slot: Int, weights: Weights, shape: DeltaShape, eps: Float, out: DevPtr): Unit =
    if shape.updates > 1 then
      val dims = NemoDelta.dimensions(shape, eps)
      for run <- runs do
        // Split at each requested mark. Both the convolution and the three updates have
        // finished at that point, so the ordinary layer copy keeps the complete state.
        val state = keeping(Seq(run))
        def advance(from: Int, until: Int): Unit =
          val row = run.row0.toLong + from
          val head = row * dims.heads
          val at = head * dims.values
          nemo.run(dims, until - from, state.inputs + slot * state.inputBytes, state.maps + slot * state.mapBytes,
            mixed.floats(row * dims.width), weights.taps, alpha.floats(head), beta.floats(3 * head), weights.decayFactor,
            weights.decayBias, gate.floats(at), weights.gain, out.floats(at))
        val done = state.after.sortBy(_.rows).foldLeft(0) { (from, mark) =>
          advance(from, mark.rows)
          copyLayer(state, mark.state, slot)
          mark.rows
        }
        advance(done, run.n)
    else if runs.nonEmpty then
      require(shape.decayMin == 0f, "single-update delta rule does not support a decay floor")
      import shape.*
      val groups    = batches(runs, usesMemory = true)
      val last      = runs.last
      val totalRows = last.row0.toLong + last.n
      if totalRows > 0L then
        val convolved = mixedRows(totalRows * mixedDim * 4L)
        val threads   = blocks(headDim, Warp).min(8) * Warp
        val chunked   = if !kernels.exact && headDim == ChunkHeadDim then kernels.recurrent.chunked else None
        for batch <- groups do
          val first    = batch.head.row0
          val rows     = batch.map(_.n).sum
          if rows > 0 then
            // A state after the last row is a copy of the live one. The kernels save the states
            // after rows before the last row.
            val (ended, kept) = keeping(batch).after.partition(_.rows == rows)
            val pass     = if kept.nonEmpty then kernels.recurrent.checking else kernels.recurrent.ordinary
            val rule     = pass.rule.getOrElse(headDim, throw IllegalArgumentException(s"no kernel for linear attention with heads of $headDim"))
            val mapsAt   = slot * batch.head.state.mapBytes
            val inputsAt = slot * batch.head.state.inputBytes
            val placed   = table(batch)
            val fuseWin  = kernel > 1 && batch.forall(_.n == 1)
            for done <- 0 until rows by MaxGridY do
              val chunk = Math.min(MaxGridY, rows - done)
              kernels.recurrent.mix.launch(mixedDim / headDim, chunk, threads)(
                mixed, convolved, placed, batch.length, inputsAt, weights.taps, first + done, mixedDim, headDim, 2 * keyHeads, kernel, eps, if fuseWin then 1 else 0,
              )
            if kernel > 1 && !fuseWin then
              if kept.isEmpty then pass.window.launch(blocks(mixedDim, 256), batch.length, 256)(mixed, placed, inputsAt, mixedDim, kernel)
              else
                val at = batch.head.state.places(_.inputs + inputsAt)
                pass.window.launch(blocks(mixedDim, 256), 1, 256)(mixed, placed, inputsAt, mixedDim, kernel, at.first, at.firstAt, at.second, at.secondAt)
            val (longRuns, shortRuns) = chunked match
              case Some(_) => batch.partition(_.n >= DeltaChunk)
              case None    => (Seq.empty, batch)
            if shortRuns.nonEmpty then
              val shortPlaced = if shortRuns.sizeIs == batch.size then placed else shortRows(shortRuns)(_.words)
              val columns = headDim * DeltaLanes / RuleThreads
              if kept.isEmpty then rule.launch(columns, valueHeads * shortRuns.length, RuleThreads)(
                convolved, beta, alpha, shortPlaced, mapsAt, weights.decayBias, weights.decayFactor, out, keyHeads, valueHeads)
              else
                val at = batch.head.state.places(_.maps + mapsAt)
                rule.launch(columns, valueHeads, RuleThreads)(
                  convolved, beta, alpha, shortPlaced, mapsAt, weights.decayBias, weights.decayFactor, out, keyHeads, valueHeads, at.first, at.firstAt, at.second, at.secondAt)
            for (prep, scan) <- chunked; run <- longRuns do
              deltaChunked(prep, scan, convolved, beta, alpha, run, mapsAt, weights, shape, out)
            for to <- ended do copyLayer(batch.head.state, to.state, slot)
            for done <- 0 until rows by MaxGridY do
              val chunk = Math.min(MaxGridY, rows - done)
              val read  = (first.toLong + done) * valueDim
              kernels.recurrent.finish.launch(valueHeads, chunk, threads)(out.floats(read), gate.floats(read), weights.gain, valueHeads, headDim, eps, if sigmoidGate then 1 else 0)

private object Recurrent:
  /** The number of threads in a block of the rule. A block takes 16 columns, an eighth of a
    * head of 128, so the blocks of one layer of a small model already occupy every multiprocessor.
    */
  private val RuleThreads      = 128
  private[cuda] val DeltaChunk = 64
  /** The most states that a pass that checks proposals keeps next to the last one (`delta_check`). */
  private val MaxKept          = 2
  /** The chunked scan in recurrent.cu has a fixed head width. */
  inline val ChunkHeadDim = 128
  /** Bytes of two arrays of floats, three more floats and a length in DeltaChunkDecay. */
  val ChunkDecayBytes = (2L * DeltaChunk + 4) * 4
  private[cuda] val ChunkBudgetBytes = 24L << 20

  /** What the layers remember of a sequence. For each layer, layer after layer, it holds the
    * matrices of the value heads (`mapBytes`) and the last inputs of its convolution (`inputBytes`).
    * Once for the sequence, it also holds the `history` of an n-gram convolution and open index
    * blocks, where present.
    *
    * @param after where a pass also leaves the state after some of its rows
    */
  final case class State(maps: DevPtr, inputs: DevPtr, mapBytes: Long, inputBytes: Long, layers: Int, history: DevPtr = DevPtr.Null, historyBytes: Long = 0L,
      after: Vector[KeptAfter[State]] = Vector.empty):
    /** Where the pass keeps `part` of the state, as the kernels take it. */
    def places(part: State => DevPtr): Places =
      def at(i: Int) = after.lift(i).fold(DevPtr.Null)(kept => part(kept.state))
      def rows(i: Int) = after.lift(i).fold(0)(_.rows)
      Places(at(0), rows(0), at(1), rows(1))

  /** Two buffers of a pass and the number of rows after which each is written. An absent buffer has no address. */
  final case class Places(first: DevPtr, firstAt: Int, second: DevPtr, secondAt: Int)

  /** The row table addresses the state directly. Advancing the sequence position leaves both the
    * table and its cache key unchanged.
    */
  final case class Run(state: State, row0: Int, n: Int, causal: Boolean):
    def words: Iterator[Long] = Iterator(state.maps.address, state.inputs.address, row0.toLong | n.toLong << 32, state.history.address)

  object Run:
    def apply(state: State, span: Span): Run = Run(state, span.row0, span.n, span.causal)

  /** The weights of a layer of linear attention that are not matrix products, all float32. */
  final case class Weights(taps: DevPtr, decayBias: DevPtr, decayFactor: DevPtr, gain: DevPtr)
