package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}
import java.lang.invoke.MethodHandle
import scallama.Sizes
import scallama.backend.{Closing, EarlyLaunches}
import scallama.loop
import scala.annotation.{nowarn, tailrec}
import java.util.Arrays
import scala.collection.IndexedSeqView
import scala.collection.mutable
import scala.util.control.NoStackTrace

/** Gives the device a pass before the host launches it.
  *
  * Decoding a token takes a few hundred kernel launches. They are the same for every token,
  * except for values that move with the position: an offset here, a count there. Each moves
  * by the same step from one token to the next. Issued one by one, they keep the host busy
  * for a good part of the time a small model's token takes. The device waits wherever the
  * host is behind. So the launches of a pass are written down as the host makes them.
  * When three passes in a row were the same launches with arguments that moved by the same
  * steps, the next pass is predicted. The prediction is the same launches with the
  * arguments moved once more, made into a CUDA graph. The device is given the whole graph
  * at the pass's first launch. The host launches the pass step by step as always, but its
  * launches are now only checked against the prediction. If they all agree, the pass is
  * done when the device is done. If one does not (attention changed the number of its
  * slices, a sequence ended), what the device computed is not what was asked for. The
  * caller waits for the device and runs the pass again, launch by launch. The caller must
  * know that the requested pass overwrites every destination of the prediction
  * (`Backend.launchEarly`).
  *
  * A pass must consist of launches alone, from its first launch to what it reads back at
  * the end. Anything else asked of the driver in between (an upload, a product of cuBLAS,
  * a memory operation) would come too late for a graph that is already running. So such a
  * pass is never predicted, and a predicted pass in which this happens counts as missed.
  * What is uploaded before the first launch is the pass's input. Its destination is written
  * down with the launches. A pass that was predicted with its input is given to the device
  * as soon as that input is there. The host may have more to do before its first launch,
  * and the device need not wait for it.
  *
  * A page table may change in place between passes. Its address must stay fixed. Once a
  * launch takes an address inside a page, the mapping and the current page must also stay
  * fixed.
  *
  * One thread at a time changes this recorder. During inference the engine thread alone records
  * launches and updates the graph. Copies on a background thread bypass this recorder.
  *
  * @param api   the driver's calls for graphs
  * @param check raises the error a driver call returned, if any
  * @param wait  waits until the device has done everything it was given
  */
private[cuda] final class Foresight(api: Foresight.Api, check: (String, Int) => Unit, wait: () => Unit) extends AutoCloseable:
  import Foresight.*
  import Parallel.{nextLaunch, reset, together}
  import Submission.*

  /** The driver reads one node at a time. All graphs of this driver reuse these buffers. */
  private final class Parameters(val arena: Arena):
    val out      = arena.allocate(ADDRESS)
    val deps     = arena.allocate(ADDRESS, MaxParallel)
    val fork     = arena.allocate(ADDRESS, MaxParallel)
    val node     = arena.allocate(72, 8) // CUDA_KERNEL_NODE_PARAMS_v2
    val values   = arena.allocate(8L * MaxArgs, 8)
    val pointers = arena.allocate(ADDRESS, MaxArgs)
    loop(MaxArgs)(a => pointers.setAtIndex(ADDRESS, a, values.asSlice(8L * a)))

  // Only the current pass records launches. Once two later passes have finished, its
  // buffer can record a new pass.
  private var walked  = Program()
  private var earlier = List.empty[Program]
  private var before  = Option.empty[Step]

  // The prediction for the next pass, whether it is ready, and the graph that holds it.
  private val foreseen             = Program()
  private var ready                = false
  private var graph: Option[Graph] = None

  // The launch sequence of the current pass; none between passes.
  private var walk: Option[Walk] = None

  // The engine thread counts each early launch at end or at the decision to repeat it.
  // Readers of counts can see the two totals at different times.
  private var ahead  = 0L
  private var missed = 0L
  private val groups = Parallel.groups()
  private val parameters = Closing.constructing(own => Parameters(own(Arena.ofShared())(_.close())))
  import parameters.*

  /** Marks the launches made inside `body` as independent siblings in a CUDA graph. Each launch
    * depends on the node or nodes before `body`, and all of them join before the first launch
    * after `body`. Up to `MaxParallel` launches share one group; any beyond that run one after
    * the other.
    */
  def parallel[A](body: => A): A =
    if walk.isEmpty then body else groups.together(body)

  /** How many passes the device was given before the host launched them, and how many were repeated. */
  def counts: EarlyLaunches = EarlyLaunches(ahead, missed)

  def submittingDirectly: Boolean = !walk.exists(_.ahead)

  /** Begins a pass. `of` says what kind of pass it is (which sequences, how many rows), and
    * `at` says where each of its sequences is. A pass follows from the one before it only if
    * it has the same kind and every sequence is one position further on. The prediction moved
    * everything by one step. A sequence that was wound back, or is another sequence, would
    * make the device write where the step leads, not where the sequence is.
    */
  def begin(of: Any, at: Seq[Int], meanwhile: () => Unit, pages: Pages = Seq.empty, beforeAhead: () => Unit = NoOp): Unit =
    def follows(previous: Step): Boolean =
      val mapped = previous.pages
      // Only the address matters here. Destructuring both pairs reads each table twice.
      def sameTables = pages.size == mapped.size && pages.lazyZip(mapped).forall((now, prior) => now._1.at == prior._1.at)
      previous.kind == of && at == previous.positions.map(_ + 1) && (pages == mapped || !earlier.exists(_.direct) && sameTables)
    if !before.exists(follows) then forget()
    before = Some(new Step(of, at, pages))
    walked.clear()
    groups.reset()
    walk = Some(Walk(if ready then Pending(beforeAhead, meanwhile) else Direct))
    // When the host launches a pass one launch at a time, the device waits for the host. In such
    // a pass the caller's other work runs first, as if Foresight were not there.
    if !ready then meanwhile()

  /** Gives the device the prediction, and does what the caller left for this moment. */
  private def give(w: Walk, pending: Pending): Walk =
    pending.beforeAhead()
    graph.foreach(g => check("cuGraphLaunch", api.launch.invokeExact(g.exec, MemorySegment.NULL): Int))
    // The graph owns its copy already, but the caller's work cannot be interrupted
    // for a retry. Only the pass itself can run twice.
    walk = Handoff
    pending.meanwhile()
    // What this work did on the device lies between the launches of the pass, as `other` has it.
    val alone  = walk.forall(now => now.plain && (now.submission ne Missed))
    val handed = w.copy(submission = if alone || walked.length >= foreseen.length then Launched else Missed, plain = w.plain && alone)
    walk = Some(handed)
    handed

  /** Records a launch the host makes. Returns false if the launch is to be issued now, and true
    * if not: the device already has it as part of the predicted pass, or the prediction was
    * missed and the whole pass will run again.
    *
    * @param values the arguments, eight bytes each; the unused bytes of a short argument are zero
    * @param fixedFrom arguments at and after this index must stay constant across passes
    * @param shared the bytes of shared memory a block is given in addition to what its kernel declares
    */
  def takes(function: Long, gridX: Int, gridY: Int, blockX: Int, values: MemorySegment, count: Int, fixedFrom: Int = MaxArgs, shared: Int = 0): Boolean =
    walk match
      case None =>
        // A launch that belongs to no pass: nothing follows from the passes before it.
        if earlier.nonEmpty || ready then forget()
        false
      case Some(w) =>
        // A pass is not predicted if it has more launches than can be written down, or a launch
        // after something was read back (what the host does then may depend on what it read).
        val group      = groups.nextLaunch()
        val written    = walked.add(function, gridX, gridY, blockX, values, count, fixedFrom, shared, group)
        val plain      = w.plain && !w.read && written
        val submission = w.submission
        if submission eq Direct then
          if plain != w.plain then walk = Some(w.copy(plain = plain))
          false
        else
          // The device is given the whole pass at the host's first launch, unless it already got
          // the pass with its input.
          val handed = submission match
            case pending: Pending => give(w, pending)
            case _ => w
          // Until the first miss, every entry of walked agrees with the prediction. Its length is
          // the cursor, so a match needs no new Walk or Option.
          val i = walked.length - 1
          if (submission ne Missed) && plain && i < foreseen.length && foreseen.same(i, walked, i) then
            if walked.length == foreseen.length then prepare(walked :: earlier)
          else if (submission ne Missed) || plain != w.plain then walk = Some(handed.copy(submission = Missed, plain = plain))
          true

  /** Notes that a kernel argument points inside a physical KV page. The prediction may move the
    * offset forward within that page, but it cannot move it past the end of the page.
    */
  def directPage(): Unit = if walk.isDefined then walked.directPage()

  /** A memory change invalidates any prediction made with the old addresses. A graph that is
    * already running may still be using the memory, so the graph must finish first.
    */
  def memory(retiring: Boolean = false): Unit = walk match
    case None => forget()
    case Some(w) if w.pending => cancel(w, w.plain && !retiring)
    case Some(w) =>
      if w.launched then wait()
      other()

  private def cancel(w: Walk, plain: Boolean): Unit =
    forget()
    walk = Some(w.copy(submission = Direct, plain = plain))
    w.handoff()

  /** Something other than a launch is asked of the driver. A pass in which this happens
    * between launches is not predicted. In a pass that was launched early, the device is past
    * that point by now, so the call waits for the device and the pass counts as missed. Before
    * the first launch, and before the device was given anything, the pass begins with this
    * operation. After the last predicted launch, the driver runs it after the graph, where the
    * host asked for it. A gather into growing scratch must exclude the entire pass, even as
    * its first operation.
    */
  def other(evenFirst: Boolean = false): Unit =
    for w <- walk if evenFirst || walked.length > 0 || w.launched do
      if w.pending then cancel(w, plain = false)
      else
        val early = w.awaited && walked.length < foreseen.length
        if early then wait()
        walk = Some(w.copy(plain = false, submission = if early && (w.submission eq Launched) then Missed else w.submission))

  /** Records that something was uploaded: `bytes` to `to`. Before a pass's first launch, uploads
    * are its input. Each upload is written down. If the uploads so far complete the input the
    * pass was predicted with, the device is given the pass now. Once the device has the pass,
    * an upload before the host's first launch is one the device began without: the driver calls
    * `other` before it uploads, which marks the pass as missed. Where the device has not been
    * given the pass, and the uploads so far are not those of the prediction, the pass runs at
    * the host's first launch, after all uploads, as the host asked.
    */
  def uploaded(to: Long, bytes: Long): Unit =
    for w <- walk if walked.length == 0 && !w.launched do
      if !walked.feed(to, bytes) then walk = Some(w.copy(plain = false))
      else w.submission match
        case pending: Pending if walked.fedAs(foreseen) => give(w, pending): Unit
        case _ => ()

  /** Something is read back from the device, and the host waits for it. At the end of a pass,
    * that is what the read is for. Before the end of a pass that was launched early, the device
    * has gone past what the host is asking about.
    */
  def reads(): Unit =
    for w <- walk do
      val early = w.awaited && walked.length < foreseen.length
      if early then wait()
      val handing = w.submission eq HandingOff
      walk = Some(w.copy(plain = w.plain && !(early && handing), read = walked.length > 0, submission = if early && !handing then Missed else w.submission))

  /** Notes that what is read back next decides what the host asks for. In a pass that was
    * launched early and has been missed, the launches since then were not issued, so nothing
    * they would write exists. The launch sequence stops here (`Repeat`), and the pass runs
    * again.
    */
  def decides(): Unit = if walk.exists(_.submission eq Missed) then repeat()

  /** Before launch, freeing the copy cancels the prediction. After launch, a shortage
    * must first undo the graph. The direct retry can then reclaim the copy.
    */
  def reclaimSnapshot(): Boolean = walk match
    case Some(w) if w.submission eq HandingOff => false
    case Some(w) if w.launched => repeat()
    case _ => true

  private def repeat(): Nothing =
    ahead += 1
    missed += 1
    throw Repeat()

  /** Whether the device was given the current pass before the host launched it. */
  def launchedEarly: Boolean = walk.exists(_.launched)

  /** Ends the pass. Returns false if a prediction was ready for it and the host then asked for
    * something else, or for less. Then the results are not to be used, and the pass is to be
    * run again.
    */
  def end(): Boolean =
    val ended = walk
    val good  = ended.forall(w => !w.ahead || (w.submission eq Launched) && walked.length == foreseen.length)
    // The launch sequence is over before anything here can fail: a launch made after this is no part of it.
    walk = None
    for w <- ended do
      // A pass for which the device was never given anything: run what the caller left for that moment.
      w.handoff()
      if w.launched then
        ahead += 1
        if !good then missed += 1
      if !good then
        forget()
        if w.launched then wait()
      else if !w.plain || walked.length == 0 then forget()
      else
        val all = walked :: earlier
        // A pass that was launched early has prepared the next while the device worked.
        if !w.ahead then prepare(all)
        walked = all.lift(Remembered).getOrElse(Program())
        earlier = all.take(Remembered)
    good

  /** Later passes cannot reuse a prediction from a launch sequence or a handoff that failed.
    * Returns true if a predicted graph had already been launched. The caller must restore
    * guarded state.
    */
  def abandon(): Boolean =
    val ended = walk
    walk = None
    forget()
    val ran = ended.exists(_.launched)
    ended.foreach { w =>
      if w.launched then wait()
      w.handoff()
    }
    ran

  private def forget(): Unit =
    earlier = Nil
    ready = false

  private def discardGraph(): Unit =
    val old = graph
    graph = None
    ready = false
    old.foreach(_.destroy())

  /** Predicts the pass after `passes` (the latest first) when the last three passes had the
    * same launches and every argument moved by the same step. The graph then holds the
    * prediction.
    */
  @nowarn("msg=Catching Throwable") // Any failed update can leave the graph a mixture of two passes.
  private def prepare(passes: List[Program]): Unit =
    def refused(e: CudaError): Boolean = !e.terminal && e.getSuppressed.isEmpty
    ready = passes match
      case latest :: before :: first :: _ if foreseen.follow(latest, before, first) =>
        graph match
          case Some(g) if g.holds(foreseen) =>
            try g.set(foreseen)
            catch case error: Throwable =>
              try discardGraph()
              catch case cleanup: Throwable =>
                if cleanup ne error then error.addSuppressed(cleanup)
                throw error
              error match
                case e: CudaError if refused(e) => ()
                case _ => throw error
          case _ =>
            discardGraph()
            try graph = Some(Closing.constructing(own => Graph(foreseen, own)))
            catch case e: CudaError if refused(e) => ()
        graph.isDefined
      case _ => false

  /** A run of launches as the device holds it, and the arguments it was last given. */
  private final class Graph(from: Program, own: Closing.Acquisition):
    private val length = from.length

    private def describe(program: Program, i: Int): Unit =
      node.fill(0)
      node.set(JAVA_LONG, 0, program.kernel(i))
      node.set(JAVA_INT, 8, program.shapes(ShapeInts * i))
      node.set(JAVA_INT, 12, program.shapes(ShapeInts * i + 1))
      node.set(JAVA_INT, 16, 1)
      node.set(JAVA_INT, 20, program.shapes(ShapeInts * i + 2))
      node.set(JAVA_INT, 24, 1)
      node.set(JAVA_INT, 28, 1)
      node.set(JAVA_INT, 32, program.shapes(ShapeInts * i + 3))
      loop(program.counts(i))(a => values.setAtIndex(JAVA_LONG, a, program.argument(i * MaxArgs + a)))
      node.set(ADDRESS, 40, pointers)

    // Launches without a group chain one after the other. Launches that share a positive group
    // id fork from the node or nodes before the group, and join at the first node after it.
    private val built: MemorySegment =
      check("cuGraphCreate", api.create.invokeExact(out, 0): Int)
      own(out.get(ADDRESS, 0))(destroyBuilt)
    private val nodes: IArray[MemorySegment] =
      val added = new Array[MemorySegment](length)
      @tailrec def build(i: Int, depCount: Int, forkCount: Int, openGroup: Int): Unit =
        if i < length then
          val g = from.group(i)
          val (usePtr, useCount, nextFork, nextOpen, nextIdx) =
            if g == 0 then (deps, depCount, 0, 0, 0)
            else if g == openGroup then (fork, forkCount, forkCount, openGroup, depCount)
            else
              if depCount > 0 then MemorySegment.copy(deps, 0L, fork, 0L, depCount.toLong * ADDRESS.byteSize())
              (fork, depCount, depCount, g, 0)
          describe(from, i)
          check("cuGraphAddKernelNode", api.addKernel.invokeExact(out, built, if useCount == 0 then MemorySegment.NULL else usePtr, useCount.toLong, node): Int)
          val handle = out.get(ADDRESS, 0)
          added(i) = handle
          deps.setAtIndex(ADDRESS, nextIdx, handle)
          build(i + 1, nextIdx + 1, nextFork, nextOpen)
      build(0, 0, 0, 0)
      IArray.from(added)
    val exec: MemorySegment =
      check("cuGraphInstantiate", api.instantiate.invokeExact(out, built, 0L): Int)
      own(out.get(ADDRESS, 0))(destroyExec)
    // The installed arguments change only after every node update has succeeded.
    // The kernels and groups stay the same for the lifetime of this graph.
    private val installed = Program()
    installed.copy(from)

    /** Whether `program` is the launches and dependency structure of this graph, whatever their arguments. */
    def holds(program: Program): Boolean = installed.sameGraph(program)

    /** Gives the launches the arguments and shapes of `program` where they differ. */
    def set(program: Program): Unit =
      loop(length) { i =>
        if !installed.same(i, program, i) then
          describe(program, i)
          check("cuGraphExecKernelNodeSetParams", api.setParams.invokeExact(exec, nodes(i), node): Int)
      }
      installed.copy(program)

    private def destroyExec(handle: MemorySegment): Unit = check("cuGraphExecDestroy", api.execDestroy.invokeExact(handle): Int)
    private def destroyBuilt(handle: MemorySegment): Unit = check("cuGraphDestroy", api.graphDestroy.invokeExact(handle): Int)
    def destroy(): Unit = Closing.inOrder(() => destroyExec(exec), () => destroyBuilt(built))

  def close(): Unit =
    try discardGraph()
    finally arena.close()

private[cuda] object Foresight:
  /** The launch sequence of a pass ended early: its caller runs the pass again. */
  final class Repeat extends RuntimeException("a pass given ahead was missed") with NoStackTrace

  type Pages = Seq[(CudaKvPages.Published, Int)]
  private final case class Step(kind: Any, positions: Seq[Int], pages: Pages)
  private val NoOp: () => Unit = () => ()

  /** Only a pending prediction owes the caller work. Cancellation runs just `meanwhile`.
    * Once the graph has launched, a miss means the host must repeat the pass.
    */
  private enum Submission:
    case Direct
    case Pending(beforeAhead: () => Unit, meanwhile: () => Unit)
    case HandingOff, Launched, Missed

  private val Handoff = Some(Walk(Submission.HandingOff))

  /** A plain pass consists of launches alone after the first, all of which fit in the
    * recording. A read ends that run if another launch follows it.
    */
  private final case class Walk(submission: Submission, plain: Boolean = true, read: Boolean = false):
    import Submission.*
    inline def ahead: Boolean = submission ne Direct
    inline def launched: Boolean =
      val state = submission
      (state eq Launched) || (state eq Missed) || (state eq HandingOff)
    /** The device has the pass, and nothing has contradicted the prediction yet. */
    inline def awaited: Boolean =
      val state = submission
      (state eq Launched) || (state eq HandingOff)
    inline def pending: Boolean = submission match
      case _: Pending => true
      case _ => false
    def handoff(): Unit = submission match
      case pending: Pending => pending.meanwhile()
      case _ => ()

  /** Most arguments of a kernel (`Driver.Kernel`). */
  val MaxArgs = 20

  /** Launches of a pass that are written down; a longer pass is not predicted. */
  val Capacity = 2048

  /** Uploads before the first launch of a pass that are written down. */
  val MaxInputs = 4

  /** Most concurrent sibling launches in one `parallel` fork-join group. */
  val MaxParallel = 8

  /** The recording thread numbers groups afresh for each pass. Nested calls keep the
    * outer group. Inline access keeps the group check on every launch in the caller.
    */
  private object Parallel:
    opaque type Groups = Array[Int]
    private inline val Active = 0
    private inline val Last = 1
    private inline val Siblings = 2

    def groups(): Groups = new Array[Int](3)

    extension (groups: Groups)
      inline def reset(): Unit =
        groups(Active) = 0
        groups(Last) = 0
        groups(Siblings) = 0

      inline def together[A](inline body: A): A =
        if groups(Active) != 0 then body
        else
          val id = groups(Last) + 1
          groups(Last) = id
          groups(Active) = id
          groups(Siblings) = 0
          try body
          finally
            groups(Active) = 0
            groups(Siblings) = 0

      inline def nextLaunch(): Int =
        if groups(Active) != 0 && groups(Siblings) < MaxParallel then
          groups(Siblings) += 1
          groups(Active)
        else 0

  /** What a launch's shape is stored as: grid width, grid height, block width, and the shared memory of a block. */
  private val ShapeInts = 4

  /** The passes before the current one that are kept: what three in a row need. */
  private val Remembered = 2

  /** The driver's calls for graphs. */
  final case class Api(
      create: MethodHandle, addKernel: MethodHandle, instantiate: MethodHandle, launch: MethodHandle, setParams: MethodHandle, execDestroy: MethodHandle,
      graphDestroy: MethodHandle,
  )

  /** The launches of a pass, in the order they were made. For each launch it holds the kernel,
    * the shape of the grid and the arguments (eight bytes each). It also holds the uploads
    * before the first launch, which are the pass's input: where each upload went and how many
    * bytes. The recording thread reuses these arrays. Only this program writes them, up
    * to `held` launches and `fed` uploads. A direct page address matters only in a recorded
    * pass, so the prediction and the graph omit that flag when copying launches.
    */
  final class Program:
    private val functions  = new Array[Long](Capacity)
    private val dimensions = new Array[Int](Sizes.elements(ShapeInts, Capacity))
    private val arities    = new Array[Int](Capacity)
    private val groups     = new Array[Int](Capacity)
    private val words      = new Array[Long](Sizes.elements(Capacity, MaxArgs))
    private val fixedArgs  = mutable.ArrayBuffer.empty[Int]
    private val inputs     = new Array[Long](Sizes.elements(2, MaxInputs))
    private var held       = 0
    private var fed        = 0
    private var pageAddress = false

    def length: Int = held
    def counts(i: Int): Int = arities(i)
    def shapes(i: Int): Int = dimensions(i)
    def values: IndexedSeqView[Long] = words.view
    private[Foresight] def argument(i: Int): Long = words(i)
    private[Foresight] def kernel(i: Int): Long = functions(i)
    private[Foresight] def group(i: Int): Int = groups(i)
    private[Foresight] def direct: Boolean = pageAddress
    private[Foresight] def directPage(): Unit = pageAddress = true

    private[Foresight] def sameGraph(other: Program): Boolean =
      other.held == held && Arrays.equals(other.functions, 0, held, functions, 0, held) &&
        Arrays.equals(other.groups, 0, held, groups, 0, held)

    def clear(): Unit =
      held = 0
      fed = 0
      pageAddress = false
      fixedArgs.clear()

    /** Writes an upload down; false if there is no room for it. */
    def feed(to: Long, bytes: Long): Boolean =
      fed < MaxInputs && {
        inputs(2 * fed) = to
        inputs(2 * fed + 1) = bytes
        fed += 1
        true
      }

    /** Whether the uploads were those of `other`: as many, to the same places, of the same lengths. */
    def fedAs(other: Program): Boolean = fed == other.fed && Arrays.equals(inputs, 0, 2 * fed, other.inputs, 0, 2 * fed)

    /** Writes a launch down; false if there is no room for it. */
    def add(function: Long, gridX: Int, gridY: Int, blockX: Int, from: MemorySegment, count: Int, fixedFrom: Int = MaxArgs, shared: Int = 0, group: Int = 0): Boolean =
      held < Capacity && {
        val i = held
        functions(i) = function
        dimensions(ShapeInts * i) = gridX
        dimensions(ShapeInts * i + 1) = gridY
        dimensions(ShapeInts * i + 2) = blockX
        dimensions(ShapeInts * i + 3) = shared
        arities(i) = count
        groups(i) = group
        MemorySegment.copy(from, JAVA_LONG, 0L, words, i * MaxArgs, count)
        loop(fixedFrom, count, 1)(a => fixedArgs.addOne(i * MaxArgs + a): Unit)
        Arrays.fill(words, i * MaxArgs + count, (i + 1) * MaxArgs, 0L)
        held += 1
        true
      }

    /** Whether launch `i` is launch `j` of `other`: kernel, shape, group and arguments. */
    def same(i: Int, other: Program, j: Int): Boolean =
      functions(i) == other.functions(j) && arities(i) == other.arities(j) && groups(i) == other.groups(j) &&
        Arrays.equals(dimensions, ShapeInts * i, ShapeInts * (i + 1), other.dimensions, ShapeInts * j, ShapeInts * (j + 1)) &&
        Arrays.equals(words, i * MaxArgs, i * MaxArgs + arities(i), other.words, j * MaxArgs, j * MaxArgs + arities(i))

    private def copyLaunches(from: Program): Unit =
      held = from.length
      fed = from.fed
      fixedArgs.clear()
      fixedArgs ++= from.fixedArgs
      System.arraycopy(from.inputs, 0, inputs, 0, 2 * fed)
      System.arraycopy(from.functions, 0, functions, 0, held)
      System.arraycopy(from.arities, 0, arities, 0, held)
      System.arraycopy(from.groups, 0, groups, 0, held)

    def copy(from: Program): Unit =
      copyLaunches(from)
      System.arraycopy(from.dimensions, 0, dimensions, 0, ShapeInts * held)
      System.arraycopy(from.words, 0, words, 0, held * MaxArgs)

    /** Makes this the pass that follows `latest` when `latest`, `before` and `first` have the
      * same launches and the same uploads. Every value in the launches must also have moved
      * from `before` to `latest` by the same step as from `first` to `before`. It then moves
      * every value by that step once more. Returns false and predicts nothing if they do not
      * match.
      */
    def follow(latest: Program, before: Program, first: Program): Boolean =
      val n = latest.length
      val alike = n > 0 && before.length == n && first.length == n && latest.fedAs(before) && latest.fedAs(first) &&
        latest.fixedArgs == before.fixedArgs && latest.fixedArgs == first.fixedArgs &&
        Arrays.equals(latest.functions, 0, n, before.functions, 0, n) && Arrays.equals(latest.functions, 0, n, first.functions, 0, n) &&
        Arrays.equals(latest.arities, 0, n, before.arities, 0, n) && Arrays.equals(latest.arities, 0, n, first.arities, 0, n) &&
        Arrays.equals(latest.groups, 0, n, before.groups, 0, n) && Arrays.equals(latest.groups, 0, n, first.groups, 0, n)
      alike && latest.fixedArgs.forall(a => latest.words(a) == before.words(a)) &&
        steady(latest.dimensions, before.dimensions, first.dimensions, ShapeInts * n) && steady(latest.words, before.words, first.words, n * MaxArgs) && {
        copyLaunches(latest)
        loop(ShapeInts * n)(i => dimensions(i) = 2 * latest.dimensions(i) - before.dimensions(i))
        loop(n * MaxArgs)(i => words(i) = 2 * latest.words(i) - before.words(i))
        true
      }

  /** Whether each of the first `n` values moved from `before` to `latest` by the same step as
    * it moved from `first` to `before`.
    */
  private def steady(latest: Array[Int], before: Array[Int], first: Array[Int], n: Int): Boolean =
    @tailrec def from(i: Int): Boolean = i == n || (latest(i) - before(i) == before(i) - first(i) && from(i + 1))
    from(0)

  private def steady(latest: Array[Long], before: Array[Long], first: Array[Long], n: Int): Boolean =
    @tailrec def from(i: Int): Boolean = i == n || (latest(i) - before(i) == before(i) - first(i) && from(i + 1))
    from(0)
