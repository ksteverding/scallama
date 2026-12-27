package scallama.cuda

import scallama.backend.Closing
import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}
import scallama.backend.{Foreseen, MemoryUse}
import scala.util.Using

/** An address in device memory. It is a number underneath and costs nothing more, but it is
  * its own type: an address cannot be confused with a size or an index, and the only arithmetic
  * on it is moving by a distance.
  */
opaque type DevPtr = Long

object DevPtr:
  /** No address: what a kernel receives for an optional table that is absent. */
  val Null: DevPtr = 0L

  private[cuda] def apply(address: Long): DevPtr = address

  extension (p: DevPtr)
    /** The address `bytes` further on. */
    inline def +(bytes: Long): DevPtr = p + bytes

    /** The address `n` 32-bit floats further on. */
    inline def floats(n: Long): DevPtr = p + 4L * n

    /** The address `n` 16-bit floats further on. */
    inline def halves(n: Long): DevPtr = p + 2L * n

    /** The number itself, for the native calls and for tables of addresses. */
    inline def address: Long = p

/** The subset of the CUDA driver API the engine needs, bound through the FFM API.
  *
  * A `Driver` owns the primary context of one device. CUDA contexts are bound per OS thread;
  * every entry point calls `bind()`, so the driver may be used from any platform thread, but
  * only from one at a time.
  */
final class Driver(deviceIndex: Int = 0) extends AutoCloseable with DeviceBlocks:
  val profiling: Boolean = sys.env.get("SCALLAMA_PROFILE").exists(value => value.nonEmpty && value != "0")
  private val profile = scala.collection.mutable.LinkedHashMap.empty[String, (Long, Long)]
  private val state = Closing.constructing(take => new DriverContext(deviceIndex, take))
  import state.{api, arena, check, foresight, out, out2}
  export state.{capabilityDescribed, computeCapability, deviceName, hasAsyncCopies, hasIntegerTensorCores, multiprocessors, pciBusId, sharedMemory, target, threadsPerSm}
  override def integrated: Boolean = state.integrated
  private[cuda] def bind(): Unit = state.bind()
  private[cuda] def tuningDevice: Option[String] = state.tuningDevice
  private[cuda] def card: String = state.card
  private val UnsupportedPtxVersion = 222

  /** Free and total device memory in bytes; on a device that shares the host's memory, what the
    * host has available, less what it keeps (`SharedMemory`).
    */
  def memory: MemoryUse = if integrated then SharedMemory.free(reportedMemory) else reportedMemory

  private[cuda] def reportedMemory: MemoryUse =
    bind()
    check("cuMemGetInfo", api.memInfo.invokeExact(out, out2): Int)
    MemoryUse(free = out.get(JAVA_LONG, 0), total = out2.get(JAVA_LONG, 0))

  // A direct temporary allocation can be freed before the next physical snapshot.
  private val guard = new java.util.concurrent.atomic.AtomicReference(Option.empty[DeviceMemory])
  private[cuda] def guardAllocations(memory: DeviceMemory): Unit = guard.set(Some(memory))

  def alloc(bytes: Long): DevPtr = scallama.EncoderTiming("driver-alloc", 1) {
    guard.get().foreach(_.beforeAllocation(s"$bytes device bytes"))
    require(bytes >= 0, s"negative device allocation of $bytes bytes")
    bind()
    foresight.memory()
    if integrated then SharedMemory.reserve("cuMemAlloc", bytes, memory.total)
    val rc = api.memAlloc.invokeExact(out, bytes): Int
    if rc == 2 then
      val hint = if integrated then "The GPU shares RAM with the host." else scallama.Messages.otherPrograms
      def shortage(detail: String) = CudaError(f"out of GPU memory: needed ${bytes / 1e6}%.0f MB, $detail. $hint", outOfMemory = true)
      val detail = try
        val MemoryUse(free, total) = memory
        f"${free / 1e6}%.0f MB of ${total / 1e6}%.0f MB free"
      catch
        case error: CudaError if error.terminal =>
          error.addSuppressed(shortage("free memory unavailable"))
          throw error
        case scala.util.control.NonFatal(error) => throw shortage("free memory unavailable").initCause(error)
      throw shortage(detail)
    check("cuMemAlloc", rc)
    DevPtr(out.get(JAVA_LONG, 0))
  }

  /** Host memory that stays in physical memory, from which uploads are faster. The caller
    * releases it with `freePinned`. Any thread may ask.
    */
  def allocPinned(bytes: Long): MemorySegment =
    bind()
    if integrated then SharedMemory.reserve("cuMemAllocHost", bytes, memory.total)
    Using.resource(Arena.ofConfined()) { scope =>
      val at = scope.allocate(ADDRESS)
      check("cuMemAllocHost", api.memAllocHost.invokeExact(at, bytes): Int)
      at.get(ADDRESS, 0).reinterpret(bytes)
    }

  /** Locks a stretch of a file mapped to be read, whole pages of it, so that copies out of it need
    * no pinned buffer between. It takes no memory: the pages are the ones the page cache holds.
    * False where the device or the kernel cannot lock such pages. Any thread may ask.
    */
  private[cuda] def lockMapped(pages: MemorySegment): Boolean =
    bind()
    (api.hostRegister.invokeExact(pages, pages.byteSize(), 8 /* CU_MEMHOSTREGISTER_READ_ONLY */): Int) == 0

  /** Pins ordinary host memory in whole pages, as `allocPinned` gives it. The driver does nothing
    * else meanwhile. A copy to the card stays within what was pinned at once. Any thread may ask.
    */
  private[cuda] def pin(memory: MemorySegment): Unit =
    bind()
    check("cuMemHostRegister", api.hostRegister.invokeExact(memory, memory.byteSize(), 0): Int)

  /** Ends `pin` or `lockMapped`. */
  private[cuda] def unpin(pages: MemorySegment): Unit =
    bind()
    check("cuMemHostUnregister", api.hostUnregister.invokeExact(pages): Int)

  def freePinned(segment: MemorySegment): Unit =
    bind()
    check("cuMemFreeHost", api.memFreeHost.invokeExact(segment): Int)

  def free(ptr: DevPtr): Unit = scallama.EncoderTiming("driver-free", 1) {
    bind()
    foresight.memory(retiring = true)
    check("cuMemFree", api.memFree.invokeExact(ptr.address): Int)
  }

  override def moved(): Unit =
    bind()
    foresight.memory(retiring = true)

  /** Copies a native (for example memory-mapped) segment to the device. */
  def upload(dst: DevPtr, src: MemorySegment): Unit =
    bind()
    foresight.other()
    check("cuMemcpyHtoD", api.memcpyHtoD.invokeExact(dst.address, src, src.byteSize()): Int)
    foresight.uploaded(dst.address, src.byteSize())

  /** Queue a read from a weight file on the same stream as its consumer.
    * The model keeps read-only mappings open until the backend has synchronized.
    * Temporary host buffers still need the copy to finish reading before return.
    */
  private[cuda] def uploadWeight(dst: DevPtr, src: MemorySegment): Unit =
    if src.isMapped && src.isReadOnly then
      bind()
      foresight.other()
      check("cuMemcpyHtoDAsync", api.memcpyHtoDAsync.invokeExact(dst.address, src, src.byteSize(), MemorySegment.NULL): Int)
      foresight.uploaded(dst.address, src.byteSize())
    else upload(dst, src)

  // Synchronous CUDA copies have finished accessing pageable host memory when they come back.
  // Keep a bounded buffer in the driver's arena and release larger staging areas after the copy.
  private val StagingBytes = 1024L * 1024
  private lazy val staging = arena.allocate(StagingBytes)

  private def withStaging(bytes: Long)(copy: MemorySegment => Unit): Unit =
    if bytes <= StagingBytes then copy(staging.asSlice(0, bytes))
    else Using.resource(Arena.ofConfined())(scope => copy(scope.allocate(bytes)))

  private def uploadHeap(dst: DevPtr, heap: MemorySegment): Unit =
    withStaging(heap.byteSize()) { native => upload(dst, native.copyFrom(heap)) }

  /** Copies a whole array of numbers to the device. */
  def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit =
    val heap = src match
      case longs: Array[Long]     => MemorySegment.ofArray(longs)
      case ints: Array[Int]       => MemorySegment.ofArray(ints)
      case doubles: Array[Double] => MemorySegment.ofArray(doubles)
    uploadHeap(dst, heap)

  def upload(dst: DevPtr, src: Array[Float], elems: Int): Unit =
    require(elems >= 0 && elems <= src.length, s"upload of $elems floats from an array of ${src.length}")
    uploadHeap(dst, MemorySegment.ofArray(src).asSlice(0, elems * 4L))

  /** Copies `n` rows of `width` bytes to the device, as many at a time as the staging buffer
    * holds: `fill` writes the rows from one on into the memory it is given.
    */
  private[cuda] def uploadRows(dst: DevPtr, n: Int, width: Long)(fill: (native: MemorySegment, first: Int, count: Int) => Unit): Unit =
    val most = Math.toIntExact(StagingBytes / width)
    for first <- 0 until n by most do
      val count  = most.min(n - first)
      val native = staging.asSlice(0, count * width)
      fill(native, first, count)
      upload(dst + first * width, native)

  /** Fills `dst` from device memory. Waits for pending kernels. */
  def download(src: DevPtr, dst: Array[Float] | Array[Int]): Unit =
    val heap = dst match
      case floats: Array[Float] => MemorySegment.ofArray(floats)
      case ints: Array[Int]     => MemorySegment.ofArray(ints)
    withStaging(heap.byteSize()) { native =>
      download(src, native)
      MemorySegment.copy(native, 0, heap, 0, heap.byteSize())
    }

  /** Device memory into host memory outside the heap, as much as `dst` holds. */
  def download(src: DevPtr, dst: MemorySegment): Unit =
    bind()
    foresight.reads()
    check("cuMemcpyDtoH", api.memcpyDtoH.invokeExact(dst, src.address, dst.byteSize()): Int)


  def copy(dst: DevPtr, src: DevPtr, bytes: Long): Unit =
    bind()
    foresight.other()
    check("cuMemcpyDtoD", api.memcpyDtoD.invokeExact(dst.address, src.address, bytes): Int)

  /** Async device-to-device copy queued directly on the default stream right before a graph launch. */
  private[cuda] def copyAsyncRaw(dst: DevPtr, src: DevPtr, bytes: Long): Unit =
    bind()
    check("cuMemcpyDtoDAsync", api.memcpyDtoDAsync.invokeExact(dst.address, src.address, bytes, MemorySegment.NULL): Int)

  /** A raw pointer view has the extent remaining in the CUDA allocation that contains it. */
  private def remainingFloats(ptr: DevPtr): Long =
    bind()
    check("cuMemGetAddressRange", api.addressRange.invokeExact(out, out2, ptr.address): Int)
    (out2.get(JAVA_LONG, 0) - (ptr.address - out.get(JAVA_LONG, 0))) / 4

  private def pointerAttribute(ptr: DevPtr, attribute: Int): Long =
    bind()
    check("cuPointerGetAttribute", api.pointerAttribute.invokeExact(out, attribute, ptr.address): Int)
    out.get(JAVA_LONG, 0)

  override def allocationBytes(ptr: DevPtr): Option[Long] = CudaError.optional(pointerAttribute(ptr, 18)) // MAPPING_SIZE
  override def stillOwned(ptr: DevPtr, quiescent: Boolean): () => Boolean =
    def id = CudaError.optional(pointerAttribute(ptr, 7)) // BUFFER_ID survives until this allocation is freed
    val before = id
    () => before.exists(value => id.contains(value))

  private[cuda] def floatRange(buf: CudaBackend.DevBuf, offset: Long, count: Long): DevPtr =
    buf.ptr.floats(java.util.Objects.checkFromIndexSize(offset, count, buf.length.getOrElse(remainingFloats(buf.ptr))))

  private[cuda] def copyFloats(from: CudaBackend.DevBuf, srcOffset: Int, to: CudaBackend.DevBuf, dstOffset: Int, elems: Int, kernel: Driver#Kernel): Unit =
    val src = floatRange(from, srcOffset, elems)
    val dst = floatRange(to, dstOffset, elems)
    if elems > 0 && src != dst then
      val bytes = elems * 4L
      if Math.abs(dst.address - src.address) < bytes then temporary { allocate =>
        val staging = allocate(bytes)
        copy(staging, src, bytes)
        copy(dst, staging, bytes)
      }
      // The caller chooses the destination range independently of the sequence position.
      else kernel.launch(Kernels.blocks(elems, 256), 1, 256, fixedFrom = 1)(src, dst, elems.toLong)

  /** Zeroes `bytes` of device memory, a multiple of four. */
  def zero(dst: DevPtr, bytes: Long): Unit =
    require(bytes >= 0 && bytes % 4 == 0, s"cannot zero $bytes bytes in 32-bit words")
    bind()
    foresight.other()
    check("cuMemsetD32", api.memsetWords.invokeExact(dst.address, 0, bytes / 4): Int)

  /** Copies between the device and pinned host memory, queued behind the work the device was given: they are done once
    * it was waited for (`synchronize`), and the host memory does not change until then.
    */
  def downloadLater(src: DevPtr, dst: MemorySegment): Unit =
    bind()
    foresight.other()
    check("cuMemcpyDtoHAsync", api.memcpyDtoHAsync.invokeExact(dst, src.address, dst.byteSize(), MemorySegment.NULL): Int)
  def uploadLater(dst: DevPtr, src: MemorySegment): Unit =
    bind()
    foresight.other()
    check("cuMemcpyHtoDAsync", api.memcpyHtoDAsync.invokeExact(dst.address, src, src.byteSize(), MemorySegment.NULL): Int)

  /** Copies from pinned host memory to the device beside its work, on a stream of their own
    * that the work does not wait for unless told: `marks` events, each telling the work to wait
    * for the copies given before it was set. How pages come back while the layers before theirs
    * compute (`CudaKvOut`).
    */
  final class Beside private[Driver] (marks: Int) extends AutoCloseable:
    private def made(what: String, create: MemorySegment => Int): MemorySegment =
      check(what, create(out))
      out.get(ADDRESS, 0)
    bind()
    // Not blocking: the default stream's work does not wait for these copies by itself.
    private val handles = StreamEvents(marks,
      () => made("cuStreamCreate", at => api.streamCreate.invokeExact(at, 1): Int),
      () => made("cuEventCreate", at => api.eventCreate.invokeExact(at, 2): Int),
      stream => check("cuStreamDestroy", api.streamDestroy.invokeExact(stream): Int),
      event => check("cuEventDestroy", api.eventDestroy.invokeExact(event): Int))
    import handles.{stream, events}

    /** The copies given from now on wait for all the work the device was given so far. */
    def follow(): Unit =
      bind()
      foresight.other()
      check("cuEventRecord", api.eventRecord.invokeExact(events(marks), MemorySegment.NULL): Int)
      check("cuStreamWaitEvent", api.streamWait.invokeExact(stream, events(marks), 0): Int)

    /** Copies `src`, pinned host memory that does not change until the copy is done, to `dst`. */
    def upload(dst: DevPtr, src: MemorySegment): Unit =
      upload(dst, src, independent = false)

    /** On a background thread with a private pinned buffer and a withdrawn destination.
      * The engine thread records follow() before handoff. Its foresight state belongs to it.
      */
    private[cuda] def upload(dst: DevPtr, src: MemorySegment, independent: Boolean): Unit =
      bind()
      if !independent then foresight.other()
      check("cuMemcpyHtoDAsync", api.memcpyHtoDAsync.invokeExact(dst.address, src, src.byteSize(), stream): Int)

    /** Copies device memory to `dst`, pinned host memory that nobody reads until the copy is done. */
    def download(src: DevPtr, dst: MemorySegment): Unit =
      bind()
      foresight.reads()
      check("cuMemcpyDtoHAsync", api.memcpyDtoHAsync.invokeExact(dst, src.address, dst.byteSize(), stream): Int)

    /** Copies device memory behind the copies given so far. Any thread, as for `launch`. */
    private[cuda] def copy(dst: DevPtr, src: DevPtr, bytes: Long): Unit =
      bind()
      check("cuMemcpyDtoDAsync", api.memcpyDtoDAsync.invokeExact(dst.address, src.address, bytes, stream): Int)

    private lazy val arguments = Arguments()

    /** Queues `kernel` behind the copies given so far. The thread that uses this stream may be another
      * than the engine's: a kernel's own arguments and what is foreseen of a pass are that one's.
      */
    private[cuda] def launch(kernel: Driver#Kernel, gridX: Int, blockX: Int)(args: (DevPtr | Long | Int | Float)*): Unit =
      bind()
      arguments.set(args)
      check(kernel.launchName, api.launch.invokeExact(kernel.handle, gridX, 1, 1, blockX, 1, 1, 0, stream, arguments.params, MemorySegment.NULL): Int)

    /** Mark `at` stands for the copies given so far. */
    def mark(at: Int): Unit =
      bind()
      check("cuEventRecord", api.eventRecord.invokeExact(events(at), stream): Int)

    /** The work given to the device from now on waits for the copies mark `at` stands for. */
    def await(at: Int): Unit =
      bind()
      foresight.other()
      check("cuStreamWaitEvent", api.streamWait.invokeExact(MemorySegment.NULL, events(at), 0): Int)

    /** Waits on the host until the copies mark `at` stands for are done. */
    def settle(at: Int): Unit =
      bind()
      check("cuEventSynchronize", api.eventSync.invokeExact(events(at)): Int)

    /** Waits on the host until every copy given is done. */
    def finish(): Unit =
      bind()
      check("cuStreamSynchronize", api.streamSync.invokeExact(stream): Int)

    def close(): Unit =
      bind()
      handles.close(finish, state.waitForContext)

  def beside(marks: Int): Beside = Beside(marks)

  def synchronize(): Unit = scallama.EncoderTiming("driver-sync", 1) {
    bind()
    foresight.other()
    check("cuCtxSynchronize", api.ctxSynchronize.invokeExact(): Int)
  }

  /** Runs `pass` and returns what it returns. A pass that has come several times with its
    * launches moving in step may be given to the device whole before it is walked: `of`
    * tells the kinds of passes apart and `at` says where each of its sequences stands,
    * one further each time. If the walk then asks for something else, the device is waited
    * for and `pass` is run a second time. Its actual writes must cover every destination
    * the prediction could write. `meanwhile` is run once: when the device has
    * been given the pass, or before the pass where it is not given ahead.
    */
  def foreseen[A](of: Any, at: Seq[Int], meanwhile: () => Unit)(pass: => A): A =
    foreseen(of, at, meanwhile, Seq.empty)(pass)

  private[cuda] def foreseen[A](of: Any, at: Seq[Int], meanwhile: () => Unit, pages: Foresight.Pages,
      beforeAhead: () => Unit = () => (), restore: () => Unit = () => ())(pass: => A): A =
    def walked(handoff: () => Unit, arm: () => Unit): Option[A] = Closing.constructing { rollback =>
      bind()
      rollback(foresight) { f => if f.abandon() then restore() }
      foresight.begin(of, at, () => { handoff(); bind() }, pages, arm)
      val result = pass
      bind()
      // Only a pass that the device was given ahead has saved the state it may have to take back.
      val ahead = foresight.launchedAhead
      if foresight.end() then Some(result) else { if ahead then restore(); None }
    }
    if profiling then
      meanwhile()
      pass
    else
      val first =
        try walked(meanwhile, beforeAhead)
        catch case repeat: Foresight.Repeat =>
          // What failed while the pass was taken back: the state it would be repeated from is not there.
          repeat.getSuppressed.headOption.foreach(throw _)
          None
      first.orElse(walked(() => (), () => ())).getOrElse(throw IllegalStateException("a pass that was not given ahead was missed"))

  /** How many passes the device was given ahead, and how many of those had to be repeated. */
  def foreseenPasses: Foreseen = foresight.counts

  /** Said before something is read back that the rest of the pass goes by. */
  private[cuda] def decides(): Unit = foresight.decides()
  private[cuda] def directPage(): Unit = foresight.directPage()
  private[cuda] def launchedAhead: Boolean = foresight.launchedAhead
  private[cuda] def submittingDirectly: Boolean = foresight.submittingDirectly
  private[cuda] def parallel[A](body: => A): A = foresight.parallel(body)

  /** cuBLAS cannot interrupt a graph. A gather into growing scratch must also
    * exclude the pass when it precedes the first recorded launch.
    */
  def aside(gathering: Boolean = false): Unit =
    bind()
    foresight.other(evenFirst = gathering)

  /** Loads a module from PTX text.
    *
    * A toolkit newer than the driver emits a PTX version the driver rejects, even when the code
    * uses nothing new. In that case the `.version` directive is lowered step by step and the
    * load retried.
    */
  def loadModule(ptx: String): Module = loadPtx(ptx, false)

  private def loadPtx(ptx: String, eager: Boolean): Module =
    bind()
    def load(text: String): Int =
      Using.resource(Arena.ofConfined()) { scope => api.moduleLoad.invokeExact(out, scope.allocateFrom(text)): Int }
    val versionLine = """(?m)^\.version (\d+)\.(\d+)""".r
    val candidates = ptx +: versionLine.findFirstMatchIn(ptx).toSeq.flatMap { m =>
      (m.group(2).toInt - 1 to 0 by -1).map(minor => versionLine.replaceFirstIn(ptx, s".version ${m.group(1)}.$minor"))
    }
    val rc = candidates.iterator.map(load).find(_ != UnsupportedPtxVersion).getOrElse(UnsupportedPtxVersion)
    if rc == UnsupportedPtxVersion then throw CudaError("the NVIDIA driver takes no PTX version this CUDA toolkit writes (only the minor version can be lowered): update the driver, or set CUDA_HOME to a toolkit not newer than it")
    check("cuModuleLoadData", rc)
    new Module(out.get(ADDRESS, 0), eager, Option.when(api.paramCount.isEmpty && api.paramInfo.isEmpty)(ptx))

  /** Loads a module from PTX, or from device code as it is. The driver refuses device code
    * for another card (`CUDA_ERROR_NO_BINARY_FOR_GPU`) or that it is too old for.
    */
  private[cuda] def loadModule(code: KernelCode): Module = loadModule(code, eager = false)
  private[cuda] def loadModule(code: KernelCode, eager: Boolean, declarations: Option[String] = None): Module = code match
    case KernelCode.Ptx(text) => loadPtx(text, eager)
    case device @ KernelCode.Device(image) =>
      bind()
      Using.resource(Arena.ofConfined()) { scope =>
        val copy = scope.allocate(image.length.toLong).copyFrom(MemorySegment.ofArray(device.bytes))
        check("cuModuleLoadData", api.moduleLoad.invokeExact(out, copy): Int)
      }
      new Module(out.get(ADDRESS, 0), eager, if api.paramCount.isEmpty && api.paramInfo.isEmpty then declarations else None)

  final class Module private[Driver] (handle: MemorySegment, eager: Boolean, ptx: Option[String]):
    private lazy val declared = ptx.map(KernelCode.parameters).getOrElse(Map.empty[String, Int])

    // Ask once where supported. Older drivers have only indexed queries or PTX declarations.
    private def parameterCount(name: String, function: MemorySegment): Option[Int] =
      bind()
      api.paramCount.map { query =>
      check("cuFuncGetParamCount", query.invokeExact(function, out): Int)
      Math.toIntExact(out.get(JAVA_LONG, 0))
    }.orElse(api.paramInfo match
      case None => declared.get(name)
      case Some(query) =>
        val count = (0 to Foresight.MaxArgs).find { index =>
          val rc = query.invokeExact(function, index.toLong, out, out2): Int
          if rc != 1 then check("cuFuncGetParamInfo", rc)
          rc == 1
        }.getOrElse(throw IllegalArgumentException(s"$name exceeds ${Foresight.MaxArgs} kernel arguments"))
        Some(count)
    )

    // A kernel takes its name and parameter block from the driver's arena, which lives as long as
    // the model: look each one up once, so that a caller asking in every pass allocates nothing.
    private val kernels = java.util.concurrent.ConcurrentHashMap[String, Kernel]()

    /** The entry point `name`, looked up on first use and the same one afterwards. */
    def kernel(name: String): Kernel = kernels.computeIfAbsent(name, lookUp)

    private def lookUp(name: String): Kernel =
      bind()
      check(s"cuModuleGetFunction($name)", api.moduleFunction.invokeExact(out, handle, arena.allocateFrom(name)): Int)
      val function = out.get(ADDRESS, 0)
      if eager then api.funcLoad.foreach(load => check(s"cuFuncLoad($name)", load.invokeExact(function): Int))
      new Kernel(name, function, parameterCount(name, function))

    def unload(): Unit =
      bind()
      check("cuModuleUnload", api.moduleUnload.invokeExact(handle): Int)

  /** The arguments of one launch at a time: the driver has read them when the launch returns. */
  private final class Arguments:
    val values = arena.allocate(8L * Foresight.MaxArgs, 8)
    val params = arena.allocate(ADDRESS, Foresight.MaxArgs)
    for i <- 0 until Foresight.MaxArgs do params.setAtIndex(ADDRESS, i, values.asSlice(8L * i))

    def set(args: Seq[DevPtr | Long | Int | Float]): Unit = scallama.loop(args.length) { i =>
      // A device pointer is a Long at run time, so three cases cover the four kinds.
      // Every value fills its eight bytes, so that launches can be compared as a whole.
      (args(i): Any) match
        case p: Long  => values.set(JAVA_LONG, 8L * i, p)
        case n: Int   => values.set(JAVA_LONG, 8L * i, n & 0xffffffffL)
        case f: Float => values.set(JAVA_LONG, 8L * i, java.lang.Float.floatToRawIntBits(f) & 0xffffffffL)
    }

  /** A kernel entry point. Arguments are marshalled into a preallocated parameter block. */
  final class Kernel private[Driver] (val name: String, private[Driver] val handle: MemorySegment, parameters: => Option[Int]):
    private lazy val arity = parameters
    private[Driver] val launchName = s"cuLaunchKernel($name)"
    private val MaxArgs   = Foresight.MaxArgs
    private val arguments = Arguments()
    import arguments.{params, values}

    /** Both the compiled launch bound and the 65,536 registers per block limit its threads. */
    lazy val maxBlockThreads: Int =
      bind()
      def attribute(id: Int): Int =
        check(s"cuFuncGetAttribute($name)", api.funcAttribute.invokeExact(out, id, handle): Int)
        out.get(JAVA_INT, 0)
      val MaxThreadsPerBlock = 0 // CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
      val NumRegs = 4 // CU_FUNC_ATTRIBUTE_NUM_REGS
      val registerLimit = 65536 / Math.max(1, attribute(NumRegs))
      Math.min(attribute(MaxThreadsPerBlock), Math.min(1024, registerLimit))

    /** How many blocks of `threads` threads of this kernel a multiprocessor holds at once, by
      * its registers and shared memory, as the driver counts them.
      */
    def residentBlocks(threads: Int): Int =
      bind()
      check(s"cuOccupancyMaxActiveBlocksPerMultiprocessor($name)", api.occupancy.invokeExact(out, handle, threads, 0L): Int)
      out.get(JAVA_INT, 0)

    /** This kernel, with leave to be launched with up to `bytes` of shared memory a block: without it a block has 48 KiB. */
    def sharing(bytes: Int): this.type =
      bind()
      val MaxDynamicSharedSize = 8 // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
      check(s"cuFuncSetAttribute($name)", api.funcSetAttribute.invokeExact(handle, MaxDynamicSharedSize, bytes): Int)
      this

    /** Queues the kernel on the default stream; it runs asynchronously.
      *
      * @param shared the bytes of shared memory a block is given beside what the kernel declares
      * @param args device pointers, and `Long`, `Int` and `Float` values, in parameter order
      */
    def launch(gridX: Int, gridY: Int, blockX: Int, fixedFrom: Int = Foresight.MaxArgs, shared: Int = 0)(args: (DevPtr | Long | Int | Float)*): Unit = profiled(name) {
      val count = args.length
      require(count <= MaxArgs, s"$name received $count arguments, maximum $MaxArgs")
      val expected = arity.getOrElse(count)
      require(count == expected, s"$name received $count arguments, expected $expected")
      arguments.set(args)
      // Unless the device has it already, as part of a pass that was foreseen.
      if !foresight.takes(handle.address, gridX, gridY, blockX, values, count, fixedFrom, shared) then
        bind()
        check(
          launchName,
          api.launch.invokeExact(handle, gridX, gridY, 1, blockX, 1, 1, shared, MemorySegment.NULL, params, MemorySegment.NULL): Int,
        )
    }

  /** Runs a GPU operation, timing it to completion when profiling is on. */
  private[cuda] inline def profiled[A](name: String)(inline op: A): A =
    EncoderCounters.submitted(name)
    if profiling then
      synchronize()
      val start = System.nanoTime()
      val result = op
      synchronize()
      val (calls, nanos) = profile.getOrElse(name, (0L, 0L))
      profile(name) = (calls + 1, nanos + System.nanoTime() - start)
      result
    else op

  /** Timings of this pass alone, excluding trials at load and earlier requests. */
  private[cuda] def profileEncoder[A](rows: Int)(run: => A): A =
    if !profiling then run
    else
      val before = profile.toMap
      val result = run
      val pass = profile.iterator.flatMap { (kernel, now) =>
        val previous = before.getOrElse(kernel, (0L, 0L))
        Option.when(now._1 > previous._1)(kernel -> (now._1 - previous._1, now._2 - previous._2))
      }.toVector
      Console.err.println(s"Encoder profile for $rows rows")
      printProfile(pass)
      result

  private def printProfile(samples: Seq[(String, (Long, Long))]): Unit =
    val total = samples.map(_._2._2).sum.max(1L)
    samples.sortBy(-_._2._2).foreach { case (kernel, (calls, nanos)) =>
      Console.err.println(f"  $kernel%-14s $calls%8d calls ${nanos / 1e6}%9.1f ms ${100.0 * nanos / total}%5.1f%% ${nanos / 1e3 / calls}%8.1f us/call")
    }

  def close(): Unit = Closing.inOrder(
    () => bind(), () => if profiling then printProfile(profile.toSeq), () => foresight.close(),
    state.unbind, state.release, () => arena.close())
