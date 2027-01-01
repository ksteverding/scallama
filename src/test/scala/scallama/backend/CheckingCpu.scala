package scallama.backend

/** The processor with what a check of proposals needs. As on a card, a pass leaves the states of Mamba, LFM's
  * convolutions and Qwen4's history after the rows it is asked for. Those of linear attention and of
  * Inkling's convolutions the processor leaves itself.
  *
  * @param pause how long each pass of a layer of Mamba waits. A pass of the target is then long beside one
  *              of the prediction layer, as in a real model.
  */
private[scallama] open class CheckingCpu(pause: Int = 0) extends CpuBackend:
  private val wanted = java.util.IdentityHashMap[Memory, Vector[KeptAfter[Memory]]]()

  // No cache can be made larger while it is set, as on a card without memory.
  private var full = false
  def refusing[A](body: => A): A =
    full = true
    try body
    finally full = false
  override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
    if left.isDefined then { left = None; throw KvLost("another program took its memory", CheckingCpu.Broke()) }
    else if full then GrownKv(cache, None)
    else super.grownKv(cache, wanted, rows)

  // How many steps are left before one fails. A cache that is made larger meanwhile is lost at once.
  private var left = Option.empty[Int]

  /** Runs `body`, in which the step after `steps` others fails, as on a card whose driver gives an error. */
  def breaking[A](steps: Int)(body: => A): A =
    left = Some(steps)
    try body
    finally left = None
  private def step(): Unit =
    left = left.map(_ - 1)
    if left.exists(_ < 0) then { left = None; throw CheckingCpu.Broke() }

  override def read(src: Buf, offset: Int, dst: Array[Float]): Unit = { step(); super.read(src, offset, dst) }
  override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit = { super.matmul(x, n)(products*); step() }

  override def deviceMemory: Option[MemoryUse] = Some(MemoryUse(1L << 30, 1L << 30))
  override private[scallama] def keepsAfter: Boolean = true

  /** The same arrays in an object of its own, which stands for this one pass. */
  override private[scallama] def keepingAfter(live: Memory, after: Vector[KeptAfter[Memory]]): Memory =
    wanted.clear()
    val checked = live.copy(after = after)
    for mark <- after do live.history.copyToArray(mark.state.history): Unit
    wanted.put(checked, after): Unit
    checked

  /** Works through the rows of each run in parts that end where a state is wanted. */
  private def inParts(runs: Seq[Continued], slot: Int)(advance: Continued => Unit): Unit =
    for run <- runs do
      val span = run.span
      def part(from: Int, until: Int): Unit = advance(run.copy(span = span.copy(span.row0 + from, until - from, span.pos0 + from)))
      val last = wanted.getOrDefault(run.memory, Vector.empty).foldLeft(0) { (from, mark) =>
        part(from, mark.rows)
        for (live, kept) <- Seq(run.memory.maps -> mark.state.maps, run.memory.inputs -> mark.state.inputs) do live(slot).copyToArray(kept(slot)): Unit
        mark.rows
      }
      part(last, span.n)

  override private[scallama] def mamba(projected: Buf, runs: Seq[Continued], slot: Int, weights: MambaWeights[Weight],
      shape: MambaShape, eps: Float, out: Buf): Unit =
    if pause > 0 then Thread.sleep(pause)
    inParts(runs, slot)(run => super.mamba(projected, Seq(run), slot, weights, shape, eps, out))

  override def shortConv(bcx: Buf, runs: Seq[Continued], slot: Int, taps: Weight, dim: Int, kernel: Int, out: Buf): Unit =
    inParts(runs, slot)(run => super.shortConv(bcx, Seq(run), slot, taps, dim, kernel, out))

  /** Each mark starts with the old history. Let the ordinary operations update its n-gram rows
    * and open blocks through the prefix it keeps, then run the whole pass with the live history.
    */
  private def prefixes(run: Continued): Vector[Continued] =
    wanted.getOrDefault(run.memory, Vector.empty).map { mark =>
      Continued(run.memory.copy(history = mark.state.history), run.span.copy(n = mark.rows))
    }

  override def ngramInput(state: Buf, rows: Buf, n: Int, runs: Seq[Continued], size: StreamSize, eps: Float,
      weights: NgramWeights[Weight], kernel: Int, dilation: Int): Unit =
    for run <- runs; prefix <- prefixes(run) do
      super.ngramInput(state.clone(), rows, n, Seq(prefix), size, eps, weights, kernel, dilation)
    super.ngramInput(state, rows, n, runs, size, eps, weights, kernel, dilation)

  override private[scallama] def blockIndex(index: Memory, state: Memory): Memory =
    val joined = super.blockIndex(index, state)
    val after = wanted.getOrDefault(state, Vector.empty)
    if after.nonEmpty then wanted.put(joined, after): Unit
    joined

  override def keepBlockKeys(keys: Buf, run: Continued, slot: Int, choice: BlockChoice, keyGain: Weight, eps: Float, turn: BlockRotation,
      places: Option[BlockPlaces]): Unit =
    for prefix <- prefixes(run) do super.keepBlockKeys(keys, prefix, slot, choice, keyGain, eps, turn, places)
    super.keepBlockKeys(keys, run, slot, choice, keyGain, eps, turn, places)

  override def chooseBlocks(keys: Buf, queries: Buf, run: Continued, slot: Int, choice: BlockChoice, keyGain: Weight, queryGain: Weight,
      eps: Float, turn: BlockRotation, chosen: Buf, places: Option[BlockPlaces]): Unit =
    for prefix <- prefixes(run) do super.keepBlockKeys(keys, prefix, slot, choice, keyGain, eps, turn, places)
    super.chooseBlocks(keys, queries, run, slot, choice, keyGain, queryGain, eps, turn, chosen, places)

private[scallama] object CheckingCpu:
  final class Broke extends RuntimeException("a step failed because a test asked for it")
