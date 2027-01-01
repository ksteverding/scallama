package scallama.cuda

import scallama.withValue
import scallama.backend.{Closing, MemoryFault, PageAllocation, Releasable}
import java.util.{Collections, IdentityHashMap, WeakHashMap}
import scala.collection.mutable
import scala.util.{Failure, Success, Try, Using}
import scala.util.control.NonFatal
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReference, LongAccumulator}
import scala.annotation.nowarn

/** The device memory of one backend. Everything allocated through it is released together. */
private final class DeviceMemory(driver: DeviceBlocks, encoders: Option[EncoderMemory] = None):
  private val blocks = mutable.Stack(mutable.ArrayBuffer.empty[DevPtr])

  /** Lenders of scratch that can be discarded, asked before all other lenders when memory runs
    * short (`onShortageFirst`).
    */
  private val firstLenders = mutable.ArrayBuffer.empty[() => Boolean]
  /** Lenders that can give memory back when none is left, asked in this order.
    * Each returns whether it gave any back.
    */
  private val lenders = mutable.ArrayBuffer.empty[() => Boolean]
  /** Lenders that cannot take back what they gave, asked after all the others. */
  private val lastLenders = mutable.ArrayBuffer.empty[() => Boolean]
  private var releasedAll = false
  // Set once, before a partial expert placement starts serving.
  private val reservation = new AtomicReference(Option.empty[ExpertWorkspace])
  private def workspace = reservation.get()

  /** Whether shutdown has begun. From now on shutdown owns the remaining frees, and a late
    * release by a user does nothing.
    */
  def released: Boolean = releasedAll

  /** Takes a physical memory snapshot for admission, after all completed encoder work has given its memory back.
    * No encoder can refill the workspace between that reclamation and the sizing decision.
    */
  def admitting[A](decide: => A): A =
    encoders.fold(decide)(shared => shared.exclusive { shared.discard(); decide })
  def admissionMemory = admitting(driver.memory)

  lazy val pagePool = PagePool(this)
  lazy val images = ImageWorkspace(this)

  // These allocations ask the driver alone and no lender. They are used for the probe of the
  // allocation granule and for the smaller block of an operand that gave its larger block back.
  private def unlent(bytes: Long): DevPtr =
    val ptr = driver.alloc(bytes)
    blocks.last += ptr
    ptr

  // Fix both inputs together, so every fit check and allocation uses the same geometry.
  private lazy val sizing = admitting {
    require(!releasedAll, "cannot probe a released arena")
    beforeAllocation("an allocation granule probe")
    DeviceMemory.Sizing(Fits.page(driver, unlent, ptr => freeBlock(ptr, quiescent = true)), free)
  }
  def granule: Long = sizing.granule
  // Admission hints and the engine's page pool may ask for the same geometry.
  // Only immutable plans are shared between threads. Driver allocations stay on the thread that owns them.
  private val plans = new ConcurrentHashMap[Long, PageAllocation]
  def pageAllocation(bytes: Long): PageAllocation =
    plans.computeIfAbsent(bytes, n => KvSlabs(n, granule, sizing.free))

  /** Registers `giveBack` to be asked for memory when an allocation fails. It is asked after the lenders
    * named before it, and only if what they gave was not enough. The allocation is tried once more after
    * each lender. A lender asked with `last` comes after all lenders that are not `last`, whenever they
    * were named. It is not asked at all where `sparing` says so.
    */
  def onShortage(giveBack: () => Boolean, last: Boolean = false): Unit =
    require(!releasedAll, "cannot register a lender on a released arena")
    (if last then lastLenders else lenders).addOne(giveBack): Unit

  /** Registers a lender like `onShortage`, for memory that costs least to give up. It is asked
    * before all lenders named so far: a conversation is not given up while a workspace that is
    * taken again by itself is still there.
    */
  def onShortageFirst(giveBack: () => Boolean): Unit =
    require(!releasedAll, "cannot register a lender on a released arena")
    firstLenders.prepend(giveBack): Unit

  private val spared = ScopedValue.newInstance[Boolean]()
  /** Tries `work` without lenders that would give up their memory for good. Use this when asking for
    * more memory than is needed, or when there is another way.
    */
  def sparing[A](work: => A): A = spared.withValue(true)(work)

  private val keepLent = ScopedValue.newInstance[Boolean]()
  /** Tries `work` in unlent workspace alone. It reclaims disposable scratch before it touches lent experts. */
  def keepingLent[A](work: => A): A = keepLent.withValue(true)(work)
  def lentWhole: Boolean = workspace.exists(_.lentWhole)
  def unlentRoom: Long = workspace.fold(0L)(_.unused.unlent) + pagePool.pooledBytes

  // A split test also samples physical memory to see allocations outside the arena, such as driver
  // modules and library kernels. Lent encoder scratch is returned at both snapshots.
  private val baseline = new AtomicReference(Option.empty[DeviceMemory.Snapshot])
  // Driver-side growth allowed after readiness for library code that the plan cannot load itself.
  private val allowedGrowth = new AtomicLong(0L)
  private def available(process: () => Option[Long]) = admitting(DeviceMemory.Snapshot(driver.memory.free, process(), process))
  // Outside tests, a ready split reports once if it allocates after readiness. The memory plan
  // missed something, and the card may run short. The allocation itself still happens.
  private val serving = new AtomicReference(Option.empty[String => Unit])
  private val told = AtomicBoolean()
  private val violation = new AtomicReference(Option.empty[IllegalStateException])
  def admissionFailure: Option[IllegalStateException] = violation.get()
  private def failReady(message: String): Nothing =
    val error = IllegalStateException(message)
    violation.compareAndSet(None, Some(error))
    throw violation.get().get

  /** The expert slots and upload stage are already allocated. This reserves the working space that
    * backs later scratch, KV and sequence state from the outstanding reservation, before the
    * readiness snapshot is taken. The first of `sizes` that the driver grants is taken. Each
    * refusal also returns idle memory first, as any shortage does. A shortage of the last size
    * is left to the caller.
    */
  def reserveExperts(sizes: Long*): Unit = if sizes.nonEmpty then
    require(workspace.isEmpty && sizes.forall(_ > ExpertWorkspace.Alignment))
    val _ = granule
    def granted(bytes: Long): Option[ExpertWorkspace] =
      try Some(ExpertWorkspace(allocPersistent(bytes), bytes))
      catch case shortage: CudaError if MemoryFault.allocationFailed(shortage) && bytes != sizes.last => None
    reservation.set(sizes.iterator.flatMap(granted).nextOption())

  /** The lender of the workspace's unused memory, where a workspace exists. */
  def lending(lender: ExpertWorkspace => ExpertLending): Option[ExpertLending] = workspace.map(lender)

  def ready(check: Boolean, tell: String => Unit = Console.err.println, process: () => Option[Long] = () => None, allowance: Long = 0L): Unit =
    require(allowance >= 0L, s"split growth allowance cannot be negative: $allowance")
    allowedGrowth.set(allowance)
    if check then
      val first = available(process)
      baseline.set(Some(first))
      val reading = first.used.fold("checking free memory")(bytes => s"checking $bytes bytes used by this process")
      Console.err.println(s"Split ready with ${first.free} device bytes free, $reading.")
    else serving.set(Some(tell))
  def checkReady(): Unit =
    for ready <- baseline.get() do
      admissionFailure.foreach(throw _)
      val growth = ready.growth(available(ready.process))
      val allowed = allowedGrowth.get()
      if growth > allowed then
        val note = if allowed > 0L then s", above the $allowed byte allowance for library code" else ""
        failReady(s"split device memory grew by $growth bytes after readiness$note")
  def checked[A](pass: => A): A =
    val result = pass
    checkReady()
    result
  def beforeAllocation(what: => String): Unit =
    if baseline.get().isDefined then failReady(s"split requested $what after readiness")
    else
      for tell <- serving.get() if told.compareAndSet(false, true) do
        tell(s"The split model asked the GPU for $what after it was ready, which its memory plan did not foresee: " +
          "memory may run short under load. Please report this with the model, context and card.")

  def alloc(bytes: Long): DevPtr = allocate(bytes, blocks.top)

  /** An address published by the backend can outlive any open state group. */
  def allocPersistent(bytes: Long): DevPtr = allocate(bytes, blocks.last)
  def allocSlab(bytes: Long): DevPtr = persistentWork(bytes)
  private def persistentWork(bytes: Long): DevPtr = allocate(bytes, blocks.last, workspace)
  def state(bytes: Long, trial: => Boolean = false): DevPtr = allocate(bytes, blocks.top, workspace, trial)

  private def allocate(bytes: Long, owner: mutable.ArrayBuffer[DevPtr], pool: Option[ExpertWorkspace] = None, trial: => Boolean = false): DevPtr =
    require(!releasedAll, "device memory was allocated after its backend released everything")
    if pool.isEmpty then beforeAllocation(s"$bytes device bytes")
    // A full workspace is a recoverable shortage. Drain idle ranges, or let KV try a
    // smaller layout, before giving up. The workspace itself never grows.
    def tryAlloc() = Try(pool.fold(driver.alloc(bytes)) { space =>
      if keepLent.isBound then space.takeUnlent(bytes)
      else
        driver.moved() // before experts leave the range: a step launched early may still read them
        space.take(bytes)
    })
    def recover(error: CudaError): DevPtr =
      val errors = mutable.ArrayBuffer.empty[Throwable]
      def ask(lender: => Boolean): Boolean =
        try lender
        catch
          // A retry can free the copy of the recurrent state before we ask for a
          // conversation. A failed release still takes precedence over a retry.
          case repeat: Foresight.Repeat if errors.isEmpty => throw repeat
          case NonFatal(e) => errors += e; false
      def retry(lent: Boolean): Option[DevPtr] = Option.when(lent && errors.isEmpty)(tryAlloc()).flatMap {
        case Success(ptr) => Some(ptr)
        case Failure(e: CudaError) if MemoryFault.allocationFailed(e) => None
        case Failure(e) =>
          if e ne error then e.addSuppressed(error)
          throw e
      }
      def idleOperands = retry(ask(lendExcess())).orElse(retry(ask(lendWhole())))
      // A lender that fails ends the asking. Its failure is what the caller hears of. Encoder scratch
      // that could not be freed before that does not stop any other lender from giving what it has.
      def lent(from: collection.Seq[() => Boolean], before: Int = errors.length) = from.iterator.takeWhile(_ => errors.length == before).map { lender =>
        val local = ask(lender())
        val drained = ask(pagePool.drain())
        retry(local || drained)
      }.collectFirst { case Some(ptr) => ptr }
      val result =
        if keepLent.isBound then
          retry(ask(pagePool.drain())).orElse(retry(ask(lendExcess()))).orElse(retry(encoders.exists(s => ask(s.discard()))))
            .orElse(lent(firstLenders)).orElse(retry(ask(trimOperands())))
        else
          retry(ask(pagePool.drain())).orElse(idleOperands).orElse(retry(encoders.exists(s => ask(s.discard()))))
            .orElse(lent(firstLenders ++ lenders))
            // A cache a last lender gave back can have kept the growing cache from taking the idle
            // operands (`lendWhole`).
            .orElse(if spared.isBound || errors.nonEmpty then None else lent(lastLenders).orElse(idleOperands))
      errors.headOption.foreach { first =>
        (error +: errors.tail).filterNot(_ eq first).foreach(first.addSuppressed)
        throw first
      }
      result.getOrElse {
        // An initial KV plane was allocated before the workspace existed. Releasing it can leave
        // room outside the workspace for its replacement. Keep the serving policy here, with one
        // warning; strict checks stay inside the workspace reservation.
        if pool.isEmpty || serving.get().isEmpty || trial || keepLent.isBound then throw error
        beforeAllocation(s"$bytes device bytes")
        driver.alloc(bytes)
      }
    val block = tryAlloc().recover { case error: CudaError if MemoryFault.allocationFailed(error) =>
      encoders.fold(recover(error))(_.exclusive(recover(error)))
    }.get
    owner += block
    block

  /** Keeps allocations made for a new state together until its construction succeeds.
    * While this group is open, a shortage may release blocks in the enclosing arena.
    */
  def allocatingState[A](build: => A): A = together(build).value

  private val apart = ScopedValue.newInstance[Boolean]()

  /** Whether what is being built will later be given back whole, so it shares no block with what stays. */
  def separate: Boolean = apart.isBound

  /** The same as `separate`, for memory that may be given back before the arena is, weights included
    * (`WeightSlabs`). Nothing in it may be released by itself.
    */
  def releasable[A](build: => A): Releasable[A] = apart.withValue(true)(together(build))

  @nowarn("msg=Catching Throwable") // Roll back even after a host allocation failure, then rethrow it.
  private def together[A](build: => A): Releasable[A] =
    val owned = mutable.ArrayBuffer.empty[DevPtr]
    val undos = mutable.ArrayBuffer.empty[() => Unit]
    def undoAll = undos.toVector.reverse ++ owned.toVector.reverse.map(block => () => release(block))
    blocks.push(owned)
    undoing.push(undos)
    try
      val built = pagePool.allocating(build)
      undoing.lift(1).foreach(_ ++= undos) // The state around this one can still fail.
      Releasable(built)(Closing.inOrder(undoAll*))
    catch
      case cause: Throwable =>
        undoAll.foreach { undo =>
          try undo()
          catch case NonFatal(error) => cause.addSuppressed(error)
        }
        throw cause
    finally
      blocks.pop()
      undoing.pop(): Unit
      (blocks.top ++= owned): Unit

  // The undo actions each state being built was asked to run with it, innermost state first.
  private val undoing = mutable.Stack.empty[mutable.ArrayBuffer[() => Unit]]

  /** Registers `undo` to run if the state being built now fails and rolls back what it made. */
  def onRollback(undo: () => Unit): Unit = undoing.headOption.foreach(_ += undo)

  /** Set while work runs after a readback. The device has then finished, so `release` need not
    * wait for it again.
    */
  private val completed = ScopedValue.newInstance[Boolean]()
  def afterReadback[A](work: => A): A = completed.withValue(true) {
    finishPass()
    work
  }

  // Queued launches keep every generation of an operand through the pass. Only temporary
  // operands may lend their current allocation once the host has finished issuing the pass.
  private val superseded = mutable.LinkedHashSet.empty[DeviceMemory.Allocation]
  private val used = mutable.Set.empty[Scratch]
  private val idle = mutable.Set.empty[Scratch]
  // Operands whose content the next use replaces, which `settle` may empty. They are held weakly,
  // because a pass of trials creates them in its own scope.
  private val replaceable = Collections.newSetFromMap(WeakHashMap[Scratch, java.lang.Boolean]())
  // What each of the last passes asked of its operands, the latest pass last (`DeviceMemory.Late`).
  private val late = mutable.Queue.empty[Map[Scratch, Long]]
  // The bytes of all blocks that count as scratch, those a pass has replaced included.
  private val scratchHeld = AtomicLong()
  private val scratchPeak = LongAccumulator(Math.max(_, _), 0L)

  /** The most scratch that was held at once since the trials at load (`settle`). It shows how
    * much of `Footprint.ScratchReserve` the passes need.
    */
  def mostScratch: Long = scratchPeak.get()

  private def retire(block: DeviceMemory.Allocation): Unit =
    release(block.ptr)
    scratchHeld.addAndGet(-block.scratch): Unit

  // Image operands have no claim on the next text pass. Keep the recent decode sizes, so a
  // second sequence can reclaim the whole image workspace.
  private def finishPass(remember: Boolean = true): Unit =
    if remember && used.nonEmpty then
      late.enqueue(used.iterator.map(operand => operand -> operand.asked).toMap)
      if late.size > DeviceMemory.Late then late.dequeue(): Unit
    idle ++= used
    used.clear()
    if superseded.nonEmpty then
      val old = superseded.toVector
      superseded.clear()
      Closing.inOrder(old.map(block => () => retire(block))*)

  private val inPass = ScopedValue.newInstance[Boolean]()
  // Dense splits do not use a pass, and a partial expert pool has a fixed workspace of its own.
  def warming: Boolean = inPass.isBound && inPass.get() && workspace.isEmpty && !PassScratch.active.isBound

  def pass[A](work: => A): A =
    if inPass.isBound then work else outerPass(work, remember = true)

  def imagePass[A](work: => A): A =
    require(!inPass.isBound && !PassScratch.active.isBound, "an image must own its scratch for the whole pass")
    outerPass(work, remember = false)

  private def outerPass[A](work: => A, remember: Boolean): A =
    if hasFailedFrees && workspace.nonEmpty then retryFrees()
    val result = try inPass.withValue(remember)(work)
    catch case NonFatal(error) =>
      try
        finishPass(remember)
        if scallama.DenseLoading.shortage(error) then discardIdle(): Unit
      catch case NonFatal(cleanup) =>
        if cleanup ne error then cleanup.addSuppressed(error)
        throw cleanup
      throw error
    finishPass(remember)
    result

  /** Ends what work outside a pass left open and gives back the operands it grew. On a card's
    * first start, this is the trials of the ways to multiply. A sizing at load then finds the
    * memory that a later start finds, whose trials were kept and did not run. The first pass
    * grows the operands again out of the room kept for scratch.
    */
  def settle(): Unit =
    require(!inPass.isBound, "work in a pass is settled when the pass ends")
    finishPass()
    discardIdle(): Unit
    replaceable.toArray(Array.empty[Scratch]).foreach(_.discard())
    scratchPeak.reset()

  private def discardIdle(): Boolean =
    val available = idle.toVector
    Closing.inOrder(available.map(s => () => s.discard())*)
    available.nonEmpty

  /** Asks every idle operand to give back what it holds above what the recent passes asked of it.
    * Sequences that are computing keep what their last pass used, whatever asks for memory.
    */
  private def lendExcess(): Boolean =
    // Expert scratch may be inside or outside the workspace. Where there is a workspace, only
    // operands that no recent pass asked for are given back, and they are given back whole, so
    // reclaim never needs a new range from either.
    shrinkIdle((_, asked) => workspace.isEmpty || asked == 0L)

  /** Shrinks the idle operands that hold more than the recent passes asked of them, where
    * `chosen` accepts the operand and the bytes that were asked of it.
    */
  private def shrinkIdle(chosen: (Scratch, Long) => Boolean): Boolean =
    val wide = idle.iterator.map(operand => operand -> late.iterator.flatMap(_.get(operand)).maxOption.getOrElse(0L))
      .filter((operand, asked) => asked < operand.capacity && chosen(operand, asked)).toVector
    Closing.inOrder(wide.map((operand, asked) => () => operand.shrink(asked))*)
    wide.nonEmpty

  /** Between passes, with a partial expert pool, idle operands in the workspace go back to what
    * the recent passes asked of them. The operands of a long prompt then become memory for
    * experts once it has been read.
    */
  def trim(): Unit = trimOperands(): Unit

  private def trimOperands(): Boolean =
    !inPass.isBound && workspace.exists(space => shrinkIdle((operand, _) => operand.within(space)))

  // Idle operands kept whole are what sequences compute their next pass with. A cache reports
  // whether it is the only cache there is (`CacheStorage`). If it is, the operands belong to
  // its own sequence, and it takes them when it finds no memory for what it needs. With another
  // cache present, it does not take them, and fails by itself. Inside a pass, other allocations
  // can borrow what the pass has left unclaimed. The question is asked at every shortage: a
  // cache that was given back for growth no longer counts.
  private val sole = ScopedValue.newInstance[() => Boolean]()
  def lendingIdle[A](alone: => Boolean)(grow: => A): A = sole.withValue(() => alone)(grow)
  private def lendWhole(): Boolean = (if sole.isBound then sole.get()() else inPass.isBound) && discardIdle()

  private val failedFrees = mutable.Set.empty[DevPtr]
  def hasFailedFrees = failedFrees.nonEmpty
  def retryFrees(): Unit =
    val pending = failedFrees.toSeq
    Closing.inOrder(pending.map(ptr => () => release(ptr))*)

  private def freeBlock(ptr: DevPtr, quiescent: Boolean): Unit =
    workspace.filter(_.owns(ptr)) match
      case None => releasePhysical(ptr, quiescent)
      case Some(pool) =>
        // A failed wait leaves the range in use until `retryFrees` synchronizes.
        // At shutdown the whole backing block retires, and no lease can be issued.
        if quiescent || releasedAll then
          failedFrees -= ptr
          driver.moved()
          pool.giveBack(ptr)
          blocks.foreach(_ -= ptr)
        else failedFrees += ptr

  private def releasePhysical(ptr: DevPtr, quiescent: Boolean): Unit =
    val owned = driver.stillOwned(ptr, quiescent)
    failedFrees -= ptr
    try driver.free(ptr)
    catch case NonFatal(error) =>
      if owned() then failedFrees += ptr else blocks.foreach(_ -= ptr)
      throw error
    blocks.foreach(_ -= ptr)

  /** Releases `block` once the device has finished what was launched before. */
  def release(block: DevPtr): Unit =
    if !releasedAll then
      require(blocks.exists(_.contains(block)), "attempt to free an address the arena does not own")
      val synced = Try(if !completed.isBound then driver.synchronize())
      Closing.inOrder(() => synced.get, () => freeBlock(block, synced.isSuccess))

  /** Bytes of device memory that are not in use. */
  def free: Long = driver.memory.free

  /** Bytes available for sequence caches: what the driver has free, or the free part of the
    * workspace next to a partial expert pool, plus the empty slabs that were kept.
    */
  def freeForKv: Long = kvRoom(0L)

  /** With a partial pool, the room for library code was already left outside its allocation. */
  def kvRoom(libraryCode: Long): Long = workspace.fold((free - libraryCode).max(0L))(_.free) + pagePool.pooledBytes

  /** Scratch memory that grows on demand. A replaceable operand releases its previous allocation
    * when it grows. Other scratch keeps earlier addresses for work that is still queued.
    */
  final class Scratch private[DeviceMemory] (replace: Boolean, cached: Boolean, yielding: Boolean):
    private var held = DeviceMemory.Empty
    if replace then replaceable.add(this): Unit
    // The most that the current pass, or the last pass that used it, asked for.
    private[DeviceMemory] var asked = 0L

    def capacity: Long = held.bytes

    /** The bytes `apply` gives without asking the device: its own, or those of the block that
      * stands in for it in the current pass.
      */
    def atHand: Long = if PassScratch.active.isBound then PassScratch.active.get().slots.get(this).fold(capacity)(_.capacity.max(capacity)) else capacity

    def discard(): Unit =
      idle -= this
      used -= this
      shrink(0L)

    private[DeviceMemory] def within(space: ExpertWorkspace): Boolean = space.owns(held.ptr)

    /** Gives its block back and then takes a block of `bytes` in its place, from the driver alone
      * or from the workspace, so the memory just freed is available to it. It stays idle or in
      * use as it was. Where the device refuses that block too, it holds none until a pass asks again:
      * whoever needs the memory goes on asking the other lenders.
      */
    private[DeviceMemory] def shrink(bytes: Long): Unit =
      if capacity > 0 then
        val previous = held
        held = DeviceMemory.Empty
        retire(previous)
      if bytes > 0 then CudaError.unlessShort(if workspace.isEmpty then unlent(bytes) else persistentWork(bytes)).foreach(hold(_, bytes))

    /** What outlasts the passes on purpose has a place of its own in the memory plan (the stage
      * of the experts, `DecodedWeights`). It does not count as scratch.
      */
    private def hold(ptr: DevPtr, bytes: Long): Unit =
      held = DeviceMemory.Allocation(ptr, bytes, scratch = if cached || yielding then 0L else bytes)
      scratchPeak.accumulate(scratchHeld.addAndGet(held.scratch))

    /** At least `bytes` of memory, whose content the next call may replace. Replaceable scratch
      * frees the old pointer before it grows. For other scratch, `retirePrevious` frees the old
      * pointer only after the new allocation succeeds.
      */
    def apply(bytes: Long, retirePrevious: Boolean = false): DevPtr = allocation(bytes, retirePrevious).ptr

    /** An operand needed late in a pass must survive earlier allocations. Claiming it without a
      * size leaves the actual request to set what a later pass may borrow.
      */
    def claim(bytes: Long = 0L): Unit =
      if !replace && !cached then
        if used.add(this) then
          idle -= this
          asked = bytes
        else asked = asked.max(bytes)

    /** An upload belongs to this allocation. Inside a `PassScratch` scope the block can be
      * temporary and expire when the scope ends.
      */
    def allocation(bytes: Long, retirePrevious: Boolean = false): DeviceMemory.Allocation =
      require(!releasedAll, "scratch was requested from a released arena")
      claim(bytes)
      if bytes <= capacity then held
      else if PassScratch.active.isBound then
        val temporary = PassScratch.active.get().slots.getOrElseUpdate(this, scratch(replace = true))
        temporary.grow(bytes, retirePrevious)
      else grow(bytes, retirePrevious)

    private def grow(bytes: Long, retirePrevious: Boolean): DeviceMemory.Allocation =
      if bytes > capacity then
        // A split reuses its product operand only after its previous kernel finishes. Free a
        // smaller operand before growing, even when the replacement might fail.
        if replace then
          if workspace.isEmpty then beforeAllocation(s"a $bytes byte replacement")
          discard()
        val previous = held
        hold(persistentWork(bytes), bytes)
        if previous.ptr != DevPtr.Null then
          if retirePrevious then retire(previous) else superseded += previous
      held

  // Calibration must not replace serving addresses or strand intermediate sizes. Trial scratch
  // uses synchronized replacement when it grows, and unwinds before slot admission.
  def trialScratch[A](run: => A): A = PassScratch.during(run)

  /** @param yielding whether a cache made or grown between passes may take what this operand holds
    *                 when it finds no memory. This happens before any named lender gives memory
    *                 (`onShortageFirst`) and before the cache waits in host memory. It is for an
    *                 operand whose user fills it anew at every use and does without it where there
    *                 is none (`Products.decoded`). `release` waits for the device before it frees.
    *                 It is not used in a pass, which computes with what it chose its way by
    *                 (`DecodedWeights.affords`), and it is used for nothing but a cache
    *                 (`lendingIdle`): the trials at load hold addresses in it while they allocate.
    */
  def scratch(replace: Boolean = false, cached: Boolean = false, yielding: Boolean = false): Scratch =
    val operand = Scratch(replace, cached, yielding)
    if yielding then onShortageFirst(() => sole.isBound && !inPass.isBound && operand.capacity > 0 && { operand.discard(); true })
    operand

  // Device copies of small host tables. A table is recognized by being the same array object,
  // so callers keep one array for each table.
  private val tables = new IdentityHashMap[AnyRef, DevPtr]

  /** The device copy of `values`, made on the first call for this array. */
  def table(values: Array[Double] | Array[Int]): DevPtr =
    tables.computeIfAbsent(values, _ =>
      val (bytes, copy) = values match
        case doubles: Array[Double] => (doubles.length * 8L, (to: DevPtr) => driver.upload(to, doubles))
        case ints: Array[Int]       => (ints.length * 4L, (to: DevPtr) => driver.upload(to, ints))
      Closing.constructing { take =>
        val to = take(persistentWork(bytes))(release)
        copy(to)
        to
      }
    )

  def release(): Unit =
    val owned = if releasedAll then failedFrees.toVector else blocks.iterator.flatten.toVector
    releasedAll = true
    firstLenders.clear()
    lenders.clear()
    lastLenders.clear()
    idle.clear()
    used.clear()
    late.clear()
    superseded.clear()
    pagePool.forget()
    tables.clear()
    if owned.nonEmpty then
      val synced = Try(driver.synchronize())
      def releaseOwned() = Closing.inOrder(owned.map(ptr => () => freeBlock(ptr, synced.isSuccess))*)
      // The backend closes the driver next. Retry blocks confirmed as live here, and also on a
      // repeated shutdown, and keep the original failure for the caller.
      def retryPending() = Closing.inOrder(failedFrees.toVector.map(ptr => () => freeBlock(ptr, synced.isSuccess))*)
      Closing.inOrder(() => synced.get, releaseOwned, retryPending)

private object DeviceMemory:
  /** The driver can return the same address and size for a different block. Compare allocations
    * by identity when reusing their contents. `scratch` is how many of the bytes count for `mostScratch`.
    */
  final class Allocation(val ptr: DevPtr, val bytes: Long, val scratch: Long = 0L)
  private val Empty = Allocation(DevPtr.Null, 0L)

  /** The driver's allocation granule in bytes, and the bytes that were free when it was found. */
  private final case class Sizing(granule: Long, free: Long)

  private final case class Snapshot(free: Long, used: Option[Long], process: () => Option[Long]):
    def growth(now: Snapshot): Long = (used, now.used) match
      case (Some(before), Some(after)) => after - before
      case _ => free - now.free

  /** How many of the last passes that asked for an operand count for what an idle operand keeps
    * when memory runs short. A draft model, a tower and a prompt take turns with the answers on
    * the same operands, so the last pass of each of them has to be among these: a round of
    * drafting is far shorter. After that many passes without a wide one, its excess is lent. A
    * sequence that waited longer (a prompt that waits for the prefix of another) comes back as a
    * wider pass does: it asks again for what it needs.
    */
  val Late = 64

/** Growth for an optional pass belongs to that pass. Each temporary block is allocated and
  * synchronized on its own arena, including when a backend delegates to another one.
  */
private[scallama] object PassScratch:
  private[cuda] final class Scope extends AutoCloseable:
    val slots = mutable.Map.empty[DeviceMemory#Scratch, DeviceMemory#Scratch]
    def close(): Unit =
      try Closing.inOrder(slots.valuesIterator.map(s => () => s.discard()).toSeq*)
      finally slots.clear()

  private[cuda] val active = ScopedValue.newInstance[Scope]()
  def during[A](run: => A): A =
    Using.resource(Scope()) { scope =>
      active.withValue(scope)(run)
    }
