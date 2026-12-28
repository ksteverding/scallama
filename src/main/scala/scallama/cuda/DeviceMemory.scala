package scallama.cuda

import scallama.withValue
import scallama.backend.{Closing, MemoryFault, Releasable}
import java.util.{Collections, WeakHashMap}
import scala.collection.mutable
import scala.util.Try
import scala.util.control.NonFatal

/** The device memory of one backend. Everything allocated through it is released together. */
private final class DeviceMemory(driver: DeviceBlocks, encoders: Option[EncoderMemory] = None):
  private val blocks = mutable.Stack(mutable.ArrayBuffer.empty[DevPtr])

  /** Disposable scratch asked before everything else on a shortage (`onShortageFirst`). */
  private val firstLenders = mutable.ArrayBuffer.empty[() => Boolean]
  /** What can give memory back when there is none left, asked in this order; each says whether it did. */
  private val lenders = mutable.ArrayBuffer.empty[() => Boolean]
  /** What cannot take back what it gave, asked after all the others. */
  private val lastLenders = mutable.ArrayBuffer.empty[() => Boolean]
  private var releasedAll = false
  // Bound once, before a partial expert placement starts serving.
  private val reservation = new java.util.concurrent.atomic.AtomicReference(Option.empty[ExpertWorkspace])
  private def workspace = reservation.get()

  /** Shutdown owns the remaining frees. A late release by a user is a no-op. */
  def released: Boolean = releasedAll

  /** Take a physical snapshot for admission with all completed encoder work returned.
    * No encoder can refill the workspace between reclamation and the sizing decision.
    */
  def admitting[A](decide: => A): A =
    encoders.fold(decide)(shared => shared.exclusive { shared.discard(); decide })
  def admissionMemory = admitting(driver.memory)

  lazy val pagePool = PagePool(this)
  lazy val images = ImageWorkspace(this)

  // What is asked of the driver alone and of no lender: the probe of the granule, and the
  // smaller block of an operand that gave its larger one back.
  private def unlent(bytes: Long): DevPtr =
    val ptr = driver.alloc(bytes)
    blocks.last += ptr
    ptr

  // Freeze both inputs together so every fit check and allocation uses the same geometry.
  private lazy val sizing = admitting {
    require(!releasedAll, "cannot probe a released arena")
    beforeAllocation("an allocation granule probe")
    (Fits.page(driver, unlent, ptr => freeBlock(ptr, quiescent = true)), free)
  }
  def granule: Long = sizing._1
  // Admission hints and the engine's page pool may ask for the same geometry.
  // Only immutable plans cross threads. Driver allocations stay on their owner.
  private val plans = new java.util.concurrent.ConcurrentHashMap[Long, scallama.backend.PageAllocation]
  def pageAllocation(bytes: Long): scallama.backend.PageAllocation =
    plans.computeIfAbsent(bytes, n => KvSlabs(n, granule, sizing._2))

  /** Has `giveBack` asked for memory when an allocation fails, after those that were named before it and
    * only if what they gave was not enough. The allocation is tried once more after each. One that is
    * asked `last` comes after all that are not, whenever they are named, and not at all where `sparing` says so.
    */
  def onShortage(giveBack: () => Boolean, last: Boolean = false): Unit =
    require(!releasedAll, "cannot register a lender on a released arena")
    (if last then lastLenders else lenders).addOne(giveBack): Unit

  /** The same for what costs least to do without, asked before all that were named so far: a conversation is
    * not given up while a workspace that is taken again by itself is there.
    */
  def onShortageFirst(giveBack: () => Boolean): Unit =
    require(!releasedAll, "cannot register a lender on a released arena")
    firstLenders.prepend(giveBack): Unit

  private val spared = ScopedValue.newInstance[Boolean]()
  /** Tries `work` without what would give its memory for good: for more than is needed, or where there is another way. */
  def sparing[A](work: => A): A = spared.withValue(true)(work)

  private val keepLent = ScopedValue.newInstance[Boolean]()
  /** Tries `work` in unlent workspace alone, reclaiming disposable scratch before touching lent experts. */
  def keepingLent[A](work: => A): A = keepLent.withValue(true)(work)
  def lentWhole: Boolean = workspace.exists(_.lentWhole)
  def unlentRoom: Long = workspace.fold(0L)(_.unused.unlent) + pagePool.pooledBytes

  // A split test also samples physical memory to see allocations outside the arena
  // (driver modules and library kernels). Return lent encoder scratch at both snapshots.
  private val baseline = new java.util.concurrent.atomic.AtomicReference(Option.empty[DeviceMemory.Snapshot])
  // Driver-side growth allowed after readiness for library code the plan cannot load itself.
  private val allowedGrowth = new java.util.concurrent.atomic.AtomicLong(0L)
  private def available(process: () => Option[Long]) = admitting(DeviceMemory.Snapshot(driver.memory.free, process(), process))
  // Outside tests a split that is ready says once that it allocated after all: the budget
  // missed something, and the card may run short. The allocation itself goes ahead.
  private val serving = new java.util.concurrent.atomic.AtomicReference(Option.empty[String => Unit])
  private val told = java.util.concurrent.atomic.AtomicBoolean()
  private val violation = new java.util.concurrent.atomic.AtomicReference(Option.empty[IllegalStateException])
  def admissionFailure: Option[IllegalStateException] = violation.get()
  private def failReady(message: String): Nothing =
    val error = IllegalStateException(message)
    violation.compareAndSet(None, Some(error))
    throw violation.get().get

  /** The slots and upload stage are already allocated. Back later scratch, KV and
    * sequence state from the outstanding reservation before taking the snapshot.
    * The first of `sizes` that the driver grants is taken (each refusal also returns
    * idle memory first, as any shortage does). A shortage of the last one is the caller's.
    */
  def reserveExperts(sizes: Long*): Unit = if sizes.nonEmpty then
    require(workspace.isEmpty && sizes.forall(_ > ExpertWorkspace.Alignment))
    val _ = granule
    def granted(bytes: Long): Option[ExpertWorkspace] =
      try Some(ExpertWorkspace(allocPersistent(bytes), bytes))
      catch case shortage: CudaError if MemoryFault.allocationFailed(shortage) && bytes != sizes.last => None
    reservation.set(sizes.iterator.flatMap(granted).nextOption())

  /** What lends the workspace's unused memory, where there is a workspace. */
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
    // A full workspace is a recoverable shortage. Drain idle ranges or let KV
    // try a smaller layout before giving up. The pool itself never grows.
    def tryAlloc() = Try(pool.fold(driver.alloc(bytes)) { space =>
      if keepLent.isBound then space.takeUnlent(bytes)
      else
        driver.moved() // before experts leave the range: a step given ahead may still read them
        space.take(bytes)
    })
    def recover(error: CudaError): DevPtr =
      val errors = mutable.ArrayBuffer.empty[Throwable]
      def ask(lender: => Boolean): Boolean = Try(lender).fold(e => { errors += e; false }, identity)
      def retry(lent: Boolean): Option[DevPtr] = Option.when(lent && errors.isEmpty)(tryAlloc()).flatMap {
        case scala.util.Success(ptr) => Some(ptr)
        case scala.util.Failure(e: CudaError) if MemoryFault.allocationFailed(e) => None
        case scala.util.Failure(e) =>
          if e ne error then e.addSuppressed(error)
          throw e
      }
      def idleOperands = retry(ask(lendExcess())).orElse(retry(ask(lendWhole())))
      // A lender that fails ends the asking: its failure is what the caller has to hear of. Scratch of an
      // encoder that could not be freed before that keeps none of them from giving what is theirs.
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
            // A cache that was given back last can have kept the idle operands from the one that grows (`lendWhole`).
            .orElse(if spared.isBound || errors.nonEmpty then None else lent(lastLenders).orElse(idleOperands))
      errors.headOption.foreach { first =>
        (error +: errors.tail).filterNot(_ eq first).foreach(first.addSuppressed)
        throw first
      }
      result.getOrElse {
        // An initial KV plane predates the pool. Releasing it can leave room
        // outside the pool for its replacement. Preserve the serving policy
        // (one warning) here, while strict checks stay inside the reservation.
        if pool.isEmpty || serving.get().isEmpty || trial || keepLent.isBound then throw error
        beforeAllocation(s"$bytes device bytes")
        driver.alloc(bytes)
      }
    val block = tryAlloc().recover { case error: CudaError if MemoryFault.allocationFailed(error) =>
      encoders.fold(recover(error))(_.exclusive(recover(error)))
    }.get
    owner += block
    block

  /** Keep allocations made for a new state together until its construction succeeds.
    * A shortage may release blocks in the enclosing arena while this group is open.
    */
  def allocatingState[A](build: => A): A = together(build).value

  private val apart = ScopedValue.newInstance[Boolean]()

  /** Whether what is being built is given back whole one day, so that it shares no block with what stays. */
  def separate: Boolean = apart.isBound

  /** The same for what may be given back before the arena is, weights included (`WeightSlabs`). Nothing
    * of it may be released by itself.
    */
  def releasable[A](build: => A): Releasable[A] = apart.withValue(true)(together(build))

  @scala.annotation.nowarn("msg=Catching Throwable") // Roll back even a host allocation failure, then rethrow it.
  private def together[A](build: => A): Releasable[A] =
    val owned = mutable.ArrayBuffer.empty[DevPtr]
    val undos = mutable.ArrayBuffer.empty[() => Unit]
    def undoAll = undos.toVector.reverse ++ owned.toVector.reverse.map(block => () => release(block))
    blocks.push(owned)
    undoing.push(undos)
    try
      val built = pagePool.allocating(build)
      undoing.lift(1).foreach(_ ++= undos) // the state around this one can still fail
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

  // What the states that are being built were asked to undo with them, the innermost first.
  private val undoing = mutable.Stack.empty[mutable.ArrayBuffer[() => Unit]]

  /** Has `undo` run if the state that is being built now fails and gives back what it made. */
  def onRollback(undo: () => Unit): Unit = undoing.headOption.foreach(_ += undo)

  /** Releases `block`, once the device has finished what was launched before. */
  private val completed = ScopedValue.newInstance[Boolean]()
  def afterReadback[A](work: => A): A = completed.withValue(true) {
    finishPass()
    work
  }

  // Queued launches keep every generation through the pass. Only temporary operands
  // may lend their current allocation once the host has finished issuing the pass.
  private val superseded = mutable.LinkedHashSet.empty[DevPtr]
  private val used = mutable.Set.empty[Scratch]
  private val idle = mutable.Set.empty[Scratch]
  // Operands whose content the next use replaces, which `settle` may empty; held weakly, as a
  // pass of trials makes them for its own scope.
  private val replaceable = Collections.newSetFromMap(WeakHashMap[Scratch, java.lang.Boolean]())
  // What each of the last passes asked of its operands, the latest last (`DeviceMemory.Late`).
  private val late = mutable.Queue.empty[Map[Scratch, Long]]

  // Image operands have no claim on the next text pass. Keep the recent
  // decode sizes so a second sequence can reclaim the whole image workspace.
  private def finishPass(remember: Boolean = true): Unit =
    if remember && used.nonEmpty then
      late.enqueue(used.iterator.map(operand => operand -> operand.asked).toMap)
      if late.size > DeviceMemory.Late then late.dequeue(): Unit
    idle ++= used
    used.clear()
    if superseded.nonEmpty then
      val old = superseded.toVector
      superseded.clear()
      Closing.inOrder(old.map(ptr => () => release(ptr))*)

  private val inPass = ScopedValue.newInstance[Boolean]()
  // Dense splits bypass pass and a partial expert pool has a fixed workspace of its own.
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

  /** Ends what work outside a pass left open and gives back the operands it grew: on a card's
    * first start, the trials of the ways to multiply. A sizing at load then finds the memory a
    * later start finds, whose trials were kept and did not run; the first pass grows the
    * operands again out of the room kept for scratch.
    */
  def settle(): Unit =
    require(!inPass.isBound, "work in a pass is settled when the pass ends")
    finishPass()
    discardIdle(): Unit
    replaceable.toArray(Array.empty[Scratch]).foreach(_.discard())

  private def discardIdle(): Boolean =
    val available = idle.toVector
    Closing.inOrder(available.map(s => () => s.discard())*)
    available.nonEmpty

  /** Has every idle operand give back what it holds above what the passes of late asked of it.
    * The sequences that compute keep what their last pass used, whatever asks for memory.
    */
  private def lendExcess(): Boolean =
    // Expert scratch may be inside or outside the workspace. Give back whole
    // idle operands only, so reclaim never needs a new range from either.
    val wide = idle.iterator.map(operand => operand -> late.iterator.flatMap(_.get(operand)).maxOption.getOrElse(0L))
      .filter((operand, asked) => asked < operand.capacity && (workspace.isEmpty || asked == 0L)).toVector
    Closing.inOrder(wide.map((operand, asked) => () => operand.shrink(asked))*)
    wide.nonEmpty

  /** Between passes, beside a partial expert pool: idle operands in the workspace go back to what the
    * passes of late asked of them. A long prompt's then become experts' memory once it is read.
    */
  def trim(): Unit = trimOperands(): Unit

  private def trimOperands(): Boolean = !inPass.isBound && workspace.exists { space =>
    val wide = idle.iterator.map(operand => operand -> late.iterator.flatMap(_.get(operand)).maxOption.getOrElse(0L))
      .filter((operand, asked) => asked < operand.capacity && operand.within(space)).toVector
    Closing.inOrder(wide.map((operand, asked) => () => operand.shrink(asked))*)
    wide.nonEmpty
  }

  // The idle operands whole are what the sequences compute their next pass with. A cache says
  // whether it is the only one there is (`CacheStorage`): then they are its own sequence's,
  // and what it finds no memory for takes them; beside another it does not, and fails by
  // itself. Inside a pass other allocations can borrow what the pass has left unclaimed.
  // It is asked at each shortage: a cache that was given back for the growth no longer counts.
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
        // A failed wait leaves the range in use until retryFrees synchronizes.
        // At shutdown the whole backing block retires and no lease can be issued.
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

  def release(block: DevPtr): Unit =
    if !releasedAll then
      require(blocks.exists(_.contains(block)), "attempt to free an address the arena does not own")
      val synced = Try(if !completed.isBound then driver.synchronize())
      Closing.inOrder(() => synced.get, () => freeBlock(block, synced.isSuccess))

  /** Bytes of device memory that are not in use. */
  def free: Long = driver.memory.free

  /** Bytes there are for the caches of sequences: what the driver has, or the workspace beside
    * a partial expert pool, and the empty slabs that were kept.
    */
  def freeForKv: Long = kvRoom(0L)

  /** A partial pool has already left the allowance outside its allocation. */
  def kvRoom(libraryCode: Long): Long = workspace.fold((free - libraryCode).max(0L))(_.free) + pagePool.pooledBytes

  /** Scratch that grows on demand. A replaceable operand releases its previous
    * allocation on growth. Other scratch retains earlier addresses for queued work.
    */
  final class Scratch private[DeviceMemory] (replace: Boolean, cached: Boolean):
    private var held = DeviceMemory.Empty
    if replace then replaceable.add(this): Unit
    // The most that the pass at hand, or the last that used it, asked for.
    private[DeviceMemory] var asked = 0L

    def capacity: Long = held.bytes

    /** The bytes `apply` gives without asking the device: its own, or those of the block that stands in for it in the pass at hand. */
    def atHand: Long = if PassScratch.active.isBound then PassScratch.active.get().slots.get(this).fold(capacity)(_.capacity.max(capacity)) else capacity

    def discard(): Unit =
      idle -= this
      used -= this
      shrink(0L)

    private[DeviceMemory] def within(space: ExpertWorkspace): Boolean = space.owns(held.ptr)

    /** Gives its block back and then takes one of `bytes` in its place, from the driver alone or
      * from the workspace: what was just freed is there for it. Whether it is idle or in use
      * stays as it was.
      */
    private[DeviceMemory] def shrink(bytes: Long): Unit =
      if capacity > 0 then
        val previous = held.ptr
        held = DeviceMemory.Empty
        release(previous)
      if bytes > 0 then held = DeviceMemory.Allocation(if workspace.isEmpty then unlent(bytes) else persistentWork(bytes), bytes)

    /** At least `bytes` of memory, whose content the next call may replace. Replaceable scratch frees the old pointer before growth.
      * For other scratch, `retirePrevious` frees the old pointer only after the new allocation succeeds. */
    def apply(bytes: Long, retirePrevious: Boolean = false): DevPtr = allocation(bytes, retirePrevious).ptr

    /** An operand needed late in a pass must survive earlier allocations. Claiming it
      * without a size leaves the actual request to set what a later pass may borrow.
      */
    def claim(bytes: Long = 0L): Unit =
      if !replace && !cached then
        if used.add(this) then
          idle -= this
          asked = bytes
        else asked = asked.max(bytes)

    /** An upload belongs to this allocation. Inside a PassScratch scope
      * the block can be temporary and expire when the scope ends.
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
        // A split reuses its product operand only after its previous kernel. Free a
        // smaller operand before growing, including when the replacement might fail.
        if replace then
          if workspace.isEmpty then beforeAllocation(s"a $bytes byte replacement")
          discard()
        val previous = held.ptr
        held = DeviceMemory.Allocation(persistentWork(bytes), bytes)
        if previous != DevPtr.Null then
          if retirePrevious then release(previous) else superseded += previous
      held

  // Calibration must not replace serving addresses or strand intermediate sizes.
  // Trial slots use synchronized replacement on growth and unwind before slot admission.
  def trialScratch[A](run: => A): A = PassScratch.during(run)

  /** @param yielding whether a cache that is made or grows between passes and finds no memory has what the operand
    *                 holds, before anything that was named gives (`onShortageFirst`) and before the cache waits in host
    *                 memory: for an operand whose user fills it anew at every use and does without it where there is
    *                 none (`Products.decoded`). `release` waits for the device before it frees. Not in a pass, which
    *                 computes with what it chose its way by (`DecodedWeights.affords`), and for nothing but a cache
    *                 (`lendingIdle`): the trials at load hold addresses in it while they allocate.
    */
  def scratch(replace: Boolean = false, cached: Boolean = false, yielding: Boolean = false): Scratch =
    val operand = Scratch(replace, cached)
    if yielding then onShortageFirst(() => sole.isBound && !inPass.isBound && operand.capacity > 0 && { operand.discard(); true })
    operand

  // Device copies of small host tables. A table is recognized by being the same array object,
  // so callers keep one array per table.
  private val tables = new java.util.IdentityHashMap[AnyRef, DevPtr]

  /** The device copy of `values`, made at the first call for this array. */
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
      // The backend closes the driver next. Retry confirmed live blocks here as well
      // as on a repeated shutdown, and retain the original failure for the caller.
      def retryPending() = Closing.inOrder(failedFrees.toVector.map(ptr => () => freeBlock(ptr, synced.isSuccess))*)
      Closing.inOrder(() => synced.get, releaseOwned, retryPending)

private object DeviceMemory:
  /** The driver can return the same address and size for a different block.
    * Compare allocations by identity when reusing their contents.
    */
  final class Allocation(val ptr: DevPtr, val bytes: Long)
  private val Empty = Allocation(DevPtr.Null, 0L)

  private final case class Snapshot(free: Long, used: Option[Long], process: () => Option[Long]):
    def growth(now: Snapshot): Long = (used, now.used) match
      case (Some(before), Some(after)) => after - before
      case _ => free - now.free

  /** How many of the last passes that asked for an operand count for what an idle operand
    * keeps at a shortage. A draft model, a tower and a prompt take turns with the answers on
    * the same operands, so the last pass of each of them has to be among these: a round of
    * drafting is far shorter. After as many passes without a wide one, its excess is lent. A
    * sequence that waited longer (a prompt that waits for the prefix of another) comes back
    * as a wider pass does: it asks again for what it needs.
    */
  val Late = 64

/** Growth for an optional pass belongs to that pass. Each temporary block is allocated
  * and synchronized on its own arena, including when a backend delegates to another one.
  */
private[scallama] object PassScratch:
  private[cuda] final class Scope extends AutoCloseable:
    val slots = mutable.Map.empty[DeviceMemory#Scratch, DeviceMemory#Scratch]
    def close(): Unit =
      try Closing.inOrder(slots.valuesIterator.map(s => () => s.discard()).toSeq*)
      finally slots.clear()

  private[cuda] val active = ScopedValue.newInstance[Scope]()
  def during[A](run: => A): A =
    scala.util.Using.resource(Scope()) { scope =>
      active.withValue(scope)(run)
    }
