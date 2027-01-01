package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT}
import scala.util.Using

/** Probe the driver without keeping a context. Keep the operation and its result so
  * that automatic placement can explain why a card is unavailable.
  */
private[scallama] object CudaDevices:
  private[cuda] abstract class DriverApi(scope: Arena) extends Bindings(Libraries.load(scope, "libcuda.so.1", "libcuda.so")):
    private val init = fn("cuInit", JAVA_INT)
    private val driverVersion = fn("cuDriverGetVersion", ADDRESS)
    val errorName = fn("cuGetErrorName", JAVA_INT, ADDRESS)

    /** CUDA_KERNEL_NODE_PARAMS_v2 needs the CUDA 12 graph entry points. Check before resolving them. */
    def initialize(out: MemorySegment, check: (String, Int) => Unit): Int =
      check("cuInit", init.invokeExact(0): Int)
      check("cuDriverGetVersion", driverVersion.invokeExact(out): Int)
      val version = out.get(JAVA_INT, 0)
      if version < 12000 then
        throw CudaError(s"The NVIDIA driver supports CUDA ${version / 1000}.${version % 1000 / 10}. " +
          "scallama needs CUDA 12 driver APIs. Install NVIDIA driver 525.60.13 or newer on Linux, or use --backend cpu.")
      version

  def available: Either[String, Unit] = Using(Arena.ofConfined()) { scope =>
    object api extends DriverApi(scope):
      val count = fn("cuDeviceGetCount", ADDRESS)
    def check(call: String, rc: Int): Unit = if rc != 0 then
      throw CudaError.driver(call, CudaError.name(api.errorName, rc), rc)
    val count = scope.allocate(JAVA_INT)
    val _ = api.initialize(count, check)
    check("cuDeviceGetCount", api.count.invokeExact(count): Int)
    Either.cond(count.get(JAVA_INT, 0) > 0, (), "the CUDA driver reports no devices")
  }.toEither.left.map {
    case error: CudaError.NoDevice => error.reason
    case error => error.getMessage
  }.flatten

  def present: Boolean = available.isRight
