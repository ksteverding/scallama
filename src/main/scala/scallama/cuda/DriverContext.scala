package scallama.cuda

import scallama.backend.Closing
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}
import java.lang.invoke.MethodHandle
import scala.util.Try
import java.util.HexFormat

/** The device, its primary context and the driver bindings used for that context. A Driver owns
  * these resources from construction through the last unbind.
  */
private final class DriverContext(deviceIndex: Int, take: Closing.Acquisition):
  val arena = take(Arena.ofShared())(_.close())

  object api extends CudaDevices.DriverApi(arena):
    val deviceGet: MethodHandle      = fn("cuDeviceGet", ADDRESS, JAVA_INT)
    val deviceName: MethodHandle     = fn("cuDeviceGetName", ADDRESS, JAVA_INT, JAVA_INT)
    lazy val deviceUuid: MethodHandle = Try(fn("cuDeviceGetUuid_v2", ADDRESS, JAVA_INT)).getOrElse(fn("cuDeviceGetUuid", ADDRESS, JAVA_INT))
    val deviceAttribute: MethodHandle = fn("cuDeviceGetAttribute", ADDRESS, JAVA_INT, JAVA_INT)
    val ctxRetain: MethodHandle      = fn("cuDevicePrimaryCtxRetain", ADDRESS, JAVA_INT)
    lazy val ctxRelease: MethodHandle = fn("cuDevicePrimaryCtxRelease_v2", JAVA_INT)
    val ctxSetCurrent: MethodHandle  = fn("cuCtxSetCurrent", ADDRESS)
    val ctxSynchronize: MethodHandle = fn("cuCtxSynchronize")
    val memInfo: MethodHandle        = fn("cuMemGetInfo_v2", ADDRESS, ADDRESS)
    lazy val pointerAttribute = fn("cuPointerGetAttribute", ADDRESS, JAVA_INT, JAVA_LONG)
    lazy val addressRange = fn("cuMemGetAddressRange_v2", ADDRESS, ADDRESS, JAVA_LONG)
    val memAlloc: MethodHandle       = fn("cuMemAlloc_v2", ADDRESS, JAVA_LONG)
    val memFree: MethodHandle        = fn("cuMemFree_v2", JAVA_LONG)
    val memAllocHost: MethodHandle   = fn("cuMemAllocHost_v2", ADDRESS, JAVA_LONG)
    val hostRegister: MethodHandle   = fn("cuMemHostRegister_v2", ADDRESS, JAVA_LONG, JAVA_INT)
    val hostUnregister: MethodHandle = fn("cuMemHostUnregister", ADDRESS)
    val memFreeHost: MethodHandle    = fn("cuMemFreeHost", ADDRESS)
    val memcpyHtoD: MethodHandle     = fn("cuMemcpyHtoD_v2", JAVA_LONG, ADDRESS, JAVA_LONG)
    val memcpyDtoH: MethodHandle     = fn("cuMemcpyDtoH_v2", ADDRESS, JAVA_LONG, JAVA_LONG)
    val memcpyDtoD: MethodHandle     = fn("cuMemcpyDtoD_v2", JAVA_LONG, JAVA_LONG, JAVA_LONG)
    val memcpyDtoDAsync: MethodHandle = fn("cuMemcpyDtoDAsync_v2", JAVA_LONG, JAVA_LONG, JAVA_LONG, ADDRESS)
    val memsetWords: MethodHandle    = fn("cuMemsetD32_v2", JAVA_LONG, JAVA_INT, JAVA_LONG)
    val memcpyHtoDAsync: MethodHandle = fn("cuMemcpyHtoDAsync_v2", JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS)
    val streamCreate: MethodHandle   = fn("cuStreamCreate", ADDRESS, JAVA_INT)
    val streamDestroy: MethodHandle  = fn("cuStreamDestroy_v2", ADDRESS)
    val streamSync: MethodHandle     = fn("cuStreamSynchronize", ADDRESS)
    val streamWait: MethodHandle     = fn("cuStreamWaitEvent", ADDRESS, ADDRESS, JAVA_INT)
    val eventCreate: MethodHandle    = fn("cuEventCreate", ADDRESS, JAVA_INT)
    val eventDestroy: MethodHandle   = fn("cuEventDestroy_v2", ADDRESS)
    val eventRecord: MethodHandle    = fn("cuEventRecord", ADDRESS, ADDRESS)
    val memcpyDtoHAsync: MethodHandle = fn("cuMemcpyDtoHAsync_v2", ADDRESS, JAVA_LONG, JAVA_LONG, ADDRESS)
    val eventSync: MethodHandle      = fn("cuEventSynchronize", ADDRESS)
    val moduleLoad: MethodHandle     = fn("cuModuleLoadData", ADDRESS, ADDRESS)
    val moduleUnload: MethodHandle   = fn("cuModuleUnload", ADDRESS)
    lazy val funcLoad = Try(fn("cuFuncLoad", ADDRESS)).toOption
    val moduleFunction: MethodHandle = fn("cuModuleGetFunction", ADDRESS, ADDRESS, ADDRESS)
    lazy val paramCount = Try(fn("cuFuncGetParamCount", ADDRESS, ADDRESS)).toOption
    lazy val paramInfo = Try(fn("cuFuncGetParamInfo", ADDRESS, JAVA_LONG, ADDRESS, ADDRESS)).toOption
    val funcAttribute: MethodHandle = fn("cuFuncGetAttribute", ADDRESS, JAVA_INT, ADDRESS)
    val funcSetAttribute: MethodHandle = fn("cuFuncSetAttribute", ADDRESS, JAVA_INT, JAVA_INT)
    val occupancy: MethodHandle = fn("cuOccupancyMaxActiveBlocksPerMultiprocessor", ADDRESS, ADDRESS, JAVA_INT, JAVA_LONG)
    val launch: MethodHandle = fn(
      "cuLaunchKernel", ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, ADDRESS, ADDRESS)
    lazy val graphs: Foresight.Api = Foresight.Api(
      fn("cuGraphCreate", ADDRESS, JAVA_INT), fn("cuGraphAddKernelNode_v2", ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS),
      fn("cuGraphInstantiateWithFlags", ADDRESS, ADDRESS, JAVA_LONG), fn("cuGraphLaunch", ADDRESS, ADDRESS),
      fn("cuGraphExecKernelNodeSetParams_v2", ADDRESS, ADDRESS, ADDRESS), fn("cuGraphExecDestroy", ADDRESS), fn("cuGraphDestroy", ADDRESS),
    )

  // Where the driver writes its answers. Each thread has places of its own, so that none reads what another asked for.
  private val answers = ThreadLocal.withInitial(() => (arena.allocate(JAVA_LONG), arena.allocate(JAVA_LONG)))
  def out: MemorySegment  = answers.get()(0)
  def out2: MemorySegment = answers.get()(1)

  def check(what: String, rc: Int): Unit =
    if rc != 0 then
      val name = CudaError.name(api.errorName, rc)
      throw CudaError.observed(deviceIndex, CudaError.driver(what, name, rc))

  private val driverApi = api.initialize(out, check)
  private[cuda] val cudaVersion: (Int, Int) = (driverApi / 1000, driverApi % 1000 / 10)

  private val device: Int =
    val rc = api.deviceGet.invokeExact(out, deviceIndex): Int
    if rc == 101 then throw CudaError(s"there is no GPU $deviceIndex here: --gpu counts from 0 in CUDA's order, the fastest first")
    check("cuDeviceGet", rc)
    out.get(JAVA_INT, 0)

  def release(): Unit = check("cuDevicePrimaryCtxRelease", api.ctxRelease.invokeExact(device): Int)
  private val context = take {
    // Check the driver version first, then resolve the matching release before retaining.
    val _ = api.ctxRelease
    check("cuDevicePrimaryCtxRetain", api.ctxRetain.invokeExact(out, device): Int)
    out.get(ADDRESS, 0)
  }(_ => release())

  private def setCurrent(ctx: MemorySegment): Unit = check("cuCtxSetCurrent", api.ctxSetCurrent.invokeExact(ctx): Int)
  def bind(): Unit = setCurrent(context)
  def unbind(): Unit = setCurrent(MemorySegment.NULL)
  take(bind())(_ => unbind())

  val deviceName: ShownName =
    val buf = arena.allocate(128)
    check("cuDeviceGetName", api.deviceName.invokeExact(buf, 128, device): Int)
    ShownName(buf.getString(0))

  private def attribute(id: Int): Int =
    check("cuDeviceGetAttribute", api.deviceAttribute.invokeExact(out, id, device): Int)
    out.get(JAVA_INT, 0)

  /** Whether the device is part of the host and shares its memory (a Jetson, a DGX Spark). */
  val integrated: Boolean = attribute(18) != 0

  /** The card's own. What the kernels may use is asked of `target`. */
  val computeCapability: CardCapability = CardCapability(attribute(75), attribute(76))

  /** This physical device and the driver's version: the GPU's UUID, the CUDA driver API version
    * and the driver's build (`DriverBuild`). Measurements on the device are found again by this
    * key (`CudaBackend`), so a driver update or another card of the same name measures
    * anew. Nothing where the driver will not say.
    */
  private[cuda] lazy val tuningDevice: Option[String] = CudaError.optional {
    val uuid = arena.allocate(16)
    check("cuDeviceGetUuid", api.deviceUuid.invokeExact(uuid, device): Int)
    val id = HexFormat.of().formatHex(uuid.toArray(ValueLayout.JAVA_BYTE))
    s"$id|$driverApi${DriverBuild.current.fold("")("|" + _)}"
  }

  /** This card as measurements on it are keyed: its name, UUID and driver version (`tuningDevice`),
    * with "unidentified" in place of the last two where the driver will not say.
    */
  private[cuda] lazy val card: String = s"${deviceName.shown}|${tuningDevice.getOrElse("unidentified")}"

  /** What the kernels are compiled for: the card's compute capability, or the newest target before
    * it when the installed compiler does not know the card (`CompileTarget`).
    */
  lazy val target: CompileTarget = Nvrtc.target(computeCapability, cudaVersion)

  /** The compute capability as a device description gives it, with the target where it differs. */
  def capabilityDescribed: String =
    if target.ownedBy(computeCapability) then computeCapability.toString else s"$computeCapability (kernels compiled for ${target.arch})"

  /** Whether the kernels compiled for this device multiply 8-bit integer matrices on tensor cores
    * (`CompileTarget.hasIntegerTensorCores`): decided by the target, not by the card.
    */
  lazy val hasIntegerTensorCores: Boolean = target.hasIntegerTensorCores

  /** Whether a kernel compiled for this device can copy device memory to shared memory while it computes. */
  lazy val hasAsyncCopies: Boolean = target.hasAsyncCopies

  /** The number of multiprocessors: how many blocks the device works on side by side, at least. */
  val multiprocessors: Int = attribute(16)
  lazy val threadsPerSm: Int = attribute(39)

  /** The most shared memory in bytes that a block can have when its kernel asks for it (`Kernel.sharing`). */
  val sharedMemory: Int = attribute(97)

  /** Where the device sits on the bus, as the management library names it: domain, bus and slot. */
  val pciBusId: String = f"${attribute(50)}%08x:${attribute(33)}%02x:${attribute(34)}%02x.0"

  def waitForContext(): Unit =
    bind()
    check("cuCtxSynchronize", api.ctxSynchronize.invokeExact(): Int)

  val foresight = Foresight(api.graphs, check, waitForContext)
