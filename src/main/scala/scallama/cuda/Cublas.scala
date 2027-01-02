package scallama.cuda

import scallama.backend.{Closing, MemoryFault}
import java.lang.foreign.{Arena, MemorySegment, SymbolLookup}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_FLOAT, JAVA_INT, JAVA_LONG}
import java.lang.invoke.MethodHandle
import java.util.concurrent.atomic.AtomicReference
import scala.collection.mutable

/** Dense matrix products from cuBLAS, on the CUDA context that is current on the calling thread.
  *
  * cuBLAS is column-major. So a row-major buffer `m[r × c]` is passed as the column-major
  * matrix `mᵀ` (c × r). The comments below use that reading.
  */
final class Cublas(driver: Driver) extends AutoCloseable:
  import Cublas.*
  private val arena = Arena.ofShared()

  private object api extends Bindings(library(arena)):
    val create: MethodHandle  = fn("cublasCreate_v2", ADDRESS)
    lazy val getVersion: MethodHandle = fn("cublasGetVersion_v2", ADDRESS, ADDRESS)
    val setWorkspace = fn("cublasSetWorkspace_v2", ADDRESS, JAVA_LONG, JAVA_LONG)
    val destroy: MethodHandle = fn("cublasDestroy_v2", ADDRESS)
    val gemmEx: MethodHandle = fn(
      "cublasGemmEx", ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT,
      JAVA_LONG, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT)
    val gemmBatchedEx: MethodHandle = fn(
      "cublasGemmBatchedEx", ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT,
      JAVA_LONG, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT)

  private val state = Cublas.State(arena, slot => {
    driver.bind()
    val create = try api.create catch case e: CudaError => throw Unavailable(e)
    create.invokeExact(slot): Int
  })
  import state.{handle, alpha, zero}

  // The fallback is installed once before the first product on a backend. Bare handles that
  // time the library alone have no engine kernels, so they report a refusal directly.
  private val fallback = new AtomicReference(Option.empty[Driver#Kernel])
  private val reported = mutable.Set.empty[Int]

  /** Bind the workspace before admission samples free memory. The handle stays on the default stream.
    * Even a binding of zero bytes disables the default pool (NVIDIA, cublasSetWorkspace).
    */
  private[cuda] def workspace(memory: DeviceMemory, limit: Long = Long.MaxValue): Unit =
    val bytes = workspaceBytes(driver.computeCapability.major).min(limit)
    val block = Option.when(bytes > 0)(CudaError.unlessShort(memory.allocPersistent(bytes))).flatten
    check("cublasSetWorkspace", api.setWorkspace.invokeExact(handle, block.getOrElse(DevPtr.Null).address, if block.isDefined then bytes else 0L): Int)

  // Both precisions use a small square product to load library code. The side is chosen, not measured.
  private inline val WarmSide = 32

  private[cuda] def warm(kernel: Driver#Kernel): Unit =
    fallback.set(Some(kernel))
    // A saved product or attention trial need not call the library during calibration.
    // Enter both library routines now, while module loads can still affect placement.
    driver.temporary { allocate =>
      val side = WarmSide
      val half = side.toLong * side * 2
      val data = allocate(4 * half)
      val tables = allocate(24)
      driver.zero(data, 4 * half)
      val (x, out) = (data + half, data + 2 * half)
      // Launch the fallback too. Loading its code when the library first refuses may be too late.
      launch(kernel, Precision.Half, true, side, side, side, 1f, data, side, x, side, out, side, None)
      halfMatmul(data, side, side, x, side, out)
      driver.upload(tables, Array(data.address, x.address, out.address))
      for transpose <- Seq(true, false) do
        batched(Precision.Half, transpose, side, side, side, 1f, tables, side, tables + 8, side, tables + 16, side, 1)
      driver.synchronize()
    }

  /** Routed models also use a float product, even after a saved calibration. */
  private[cuda] def warmFloat(): Unit =
    driver.temporary { allocate =>
      val side = WarmSide
      val bytes = side.toLong * side * 4
      val data = allocate(3 * bytes)
      driver.zero(data, 2 * bytes)
      floatMatmul(data, side, side, data + bytes, side, data + 2 * bytes)
      driver.synchronize()
    }

  private[cuda] lazy val version: Int =
    driver.bind()
    val result = arena.allocate(JAVA_INT)
    check("cublasGetVersion", api.getVersion.invokeExact(handle, result): Int)
    result.get(JAVA_INT, 0)

  /** `out[n × rows] = x[n × cols] · wᵀ` with float16 `w[rows × cols]` and `x`, and float32 `out`.
    * Products accumulate in float32 and overwrite the destination, even after a partial write.
    */
  def halfMatmul(w: DevPtr, rows: Int, cols: Int, x: DevPtr, n: Int, out: DevPtr): Unit =
    matmul(Precision.Half, w, rows, cols, x, n, out)

  private[cuda] def floatMatmul(w: DevPtr, rows: Int, cols: Int, x: DevPtr, n: Int, out: DevPtr): Unit =
    matmul(Precision.Single, w, rows, cols, x, n, out)

  private def matmul(inputs: Precision, w: DevPtr, rows: Int, cols: Int, x: DevPtr, n: Int, out: DevPtr): Unit =
    product("cublasGemmEx", driver) {
      // outᵀ (rows × n) = (wᵀ)ᵀ · xᵀ
      measured(inputs.product, 1f, rows, n, cols) {
        api.gemmEx.invokeExact(handle, Transpose, NoTranspose, rows, n, cols, alpha, w.address, inputs.code, cols, x.address, inputs.code, cols, zero,
          out.address, Single, rows, Compute32F, DefaultAlgorithm): Int
      }
    } { status =>
      replace(status, inputs, true, rows, n, cols, 1f, w, cols, x, cols, out, rows, None)
    }

  /** For each `i < count`: `C_i (m × n) = scale · op(A_i) · B_i`. `A_i` and `B_i` are stored as
    * `inputs` says, and `C_i` as float32. Products accumulate in float32. `as`, `bs` and `cs` are
    * device arrays of `count` device pointers.
    */
  def batched(inputs: Precision, transposeA: Boolean, m: Int, n: Int, k: Int, scale: Float, as: DevPtr, lda: Int, bs: DevPtr, ldb: Int, cs: DevPtr, ldc: Int, count: Int): Unit =
    product("cublasGemmBatchedEx", driver) {
      val name = if driver.profile.prompts then inputs.batch + (if transposeA then "_qk" else "_pv") else inputs.batch
      measured(name, scale, m, n, k) {
        api.gemmBatchedEx.invokeExact(handle, if transposeA then Transpose else NoTranspose, NoTranspose, m, n, k, alpha, as.address, inputs.code, lda,
          bs.address, inputs.code, ldb, zero, cs.address, Single, ldc, count, Compute32F, DefaultAlgorithm): Int
      }
    } { status =>
      replace(status, inputs, transposeA, m, n, k, scale, as, lda, bs, ldb, cs, ldc, Some(count))
    }

  // The replacement runs after the library call, outside its timing. The operands are already
  // allocated at both free-memory readings. Other work on the device can also change that free memory.
  private inline def measured(name: String, scale: Float, m: Int, n: Int, k: Int)(inline call: => Int): Int =
    val before = if driver.profiling then driver.reportedMemory.free else 0L
    val status = driver.profiled(name) {
      driver.outsideGraph()
      alpha.set(JAVA_FLOAT, 0, scale)
      if refusal.isBound then refusal.get() else call
    }
    if driver.profiling then
      val after = driver.reportedMemory.free
      if before != after || status != 0 then
        Console.err.println(s"$name m=$m n=$n k=$k status=$status free bytes $before -> $after")
    status

  private def replace(status: Int, inputs: Precision, transpose: Boolean, m: Int, n: Int, k: Int, scale: Float,
      a: DevPtr, lda: Int, b: DevPtr, ldb: Int, c: DevPtr, ldc: Int, batch: Option[Int]): Unit =
    val name = if batch.isDefined then "cublasGemmBatchedEx" else "cublasGemmEx"
    fallback.get() match
      case None => check(name, status)
      case Some(kernel) =>
        if reported.add(status) then
          Console.err.println(s"$name returned cuBLAS status $status ($inputs, m=$m n=$n k=$k, transposeA=$transpose, count=${batch.getOrElse(1)}). Using fallback_gemm.")
        driver.outsideGraph(gathering = true)
        launch(kernel, inputs, transpose, m, n, k, scale, a, lda, b, ldb, c, ldc, batch)

  private def launch(kernel: Driver#Kernel, inputs: Precision, transpose: Boolean, m: Int, n: Int, k: Int, scale: Float,
      a: DevPtr, lda: Int, b: DevPtr, ldb: Int, c: DevPtr, ldc: Int, batch: Option[Int]): Unit =
    val tiles = Math.ceilDiv(m, FallbackSide).toLong * Math.ceilDiv(n, FallbackSide)
    // Each attention head has a pointer in each table, even for a batch of one.
    val count = batch.getOrElse(1)
    if tiles > 0 then for first <- 0 until count by Kernels.MaxGridY do
      val offset = first * 8L
      kernel.launch(tiles.min(Int.MaxValue).toInt, (count - first).min(Kernels.MaxGridY), FallbackSide * FallbackSide)(
        a + offset, b + offset, c + offset, m, n, k, lda, ldb, ldc, scale,
        if transpose then 1 else 0, if inputs == Precision.Half then 1 else 0, if batch.isDefined then 1 else 0)

  def close(): Unit =
    try
      driver.bind()
      check("cublasDestroy", api.destroy.invokeExact(handle): Int)
    finally arena.close()

object Cublas:
  /** One fallback_gemm thread per output in a square tile. */
  private[cuda] inline val FallbackSide = 16

  private val AllocFailed = 3
  private def check(what: String, status: Int): Unit =
    if status != 0 then throw CudaError(s"$what failed with cuBLAS status $status", outOfMemory = status == AllocFailed)

  // A test on a card can force a refusal even when the installed library has a zero-workspace algorithm.
  private[cuda] val refusal = ScopedValue.newInstance[Int]()

  /** Only GEMMs with beta zero can be replaced after a partial launch. An execution failure or
    * an unsupported algorithm does not prove a shortage. First drain the stream, so that any
    * asynchronous failure reaches the caller before we overwrite the result.
    */
  private[cuda] inline def product(what: String, driver: DeviceBlocks)(inline call: => Int)(inline fallback: Int => Unit): Unit =
    val status = call
    status match
      case 0 => ()
      case AllocFailed | 13 | 15 => // ALLOC_FAILED, EXECUTION_FAILED, NOT_SUPPORTED
        driver.synchronize()
        fallback(status)
      case _ => check(what, status)

  /** NVIDIA's recommended sizes, https://docs.nvidia.com/cuda/cublas/index.html#cublassetworkspace */
  private[cuda] def workspaceBytes(major: Int): Long = (if major >= 9 then 32L else 4L) << 20

  /** Driver code memory reserved for products after readiness.
    * A GTX 1080 Ti (compute capability 6.1) grew by 2097152 bytes when the library loaded a
    * kernel on a shape its warm-up did not enter. That is one 2 MiB driver granule. Code memory
    * grows in 2 MiB steps, so reserve three granules: the measured load and two further shapes. */
  val LibraryCodeAllowance: Long = 3L * (2L << 20)

  // A system-wide unversioned name can belong to another installation,
  // even when the loader path contains the matching soname.
  private def library(arena: Arena): SymbolLookup =
    val names = Seq("libcublas.so", "libcublas.so.13", "libcublas.so.12", "libcublas.so.11")
    val ordered = Nvrtc.selectedMajor.fold(names)(major => names.sortBy(_ != s"libcublas.so.$major"))
    val home = Nvrtc.selectedHome.map(h => if h.endsWith("cuda_nvrtc") then h.resolveSibling("cublas") else h)
    Libraries.loadNear(arena, home, ordered*)

  private[cuda] object State:
    def apply(arena: Arena, create: MemorySegment => Int): State = Closing.constructing { take =>
      new State(take(arena)(_.close()), create)
    }

  private[cuda] final class State private(arena: Arena, create: MemorySegment => Int):
    val alpha = arena.allocate(JAVA_FLOAT)
    val zero = arena.allocateFrom(JAVA_FLOAT, 0f)
    private val slot = arena.allocate(ADDRESS)
    check("cublasCreate", create(slot))
    val handle = slot.get(ADDRESS, 0)

  private final class Unavailable(error: CudaError) extends RuntimeException(error.getMessage, error)

  private[cuda] def optional(driver: Driver, take: Closing.Acquisition): Option[Cublas] =
    // Prefer cuBLAS next to the selected compiler on mixed-toolkit hosts.
    val _ = driver.target
    def unavailable(error: Throwable): Option[Cublas] =
      Console.err.println(s"cuBLAS unavailable, large batches will be slower: ${error.getMessage}")
      None
    try Some(take(Cublas(driver))(_.close()))
    catch
      case e: Unavailable if e.getSuppressed.isEmpty => unavailable(e)
      case e: CudaError if MemoryFault.allocationFailed(e) => unavailable(e)

  /** How the numbers of a matrix are stored: the library's code for the type and the bytes of one number. */
  enum Precision(private[Cublas] val code: Int, val bytes: Int, private[Cublas] val product: String, private[Cublas] val batch: String):
    case Single extends Precision(Cublas.Single, 4, "cublas_gemm_f32", "cublas_gemm_batched_f32")
    case Half extends Precision(Cublas.Half, 2, "cublas_gemm_f16", "cublas_gemm_batched_f16")

  private val NoTranspose      = 0
  private val Transpose        = 1
  private val Single           = 0  // CUDA_R_32F
  private val Half             = 2  // CUDA_R_16F
  private val Compute32F       = 68 // CUBLAS_COMPUTE_32F
  private val DefaultAlgorithm = -1 // CUBLAS_GEMM_DEFAULT
