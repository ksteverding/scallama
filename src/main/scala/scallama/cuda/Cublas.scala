package scallama.cuda

import scallama.backend.Closing
import java.lang.foreign.{Arena, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_FLOAT, JAVA_INT, JAVA_LONG}
import java.lang.invoke.MethodHandle
import scala.util.Try

/** Dense matrix products from cuBLAS, on the context that is current on the calling thread.
  *
  * cuBLAS is column-major. A row-major buffer `m[r × c]` is therefore passed as the column-major
  * matrix `mᵀ` (c × r); the comments below use that reading.
  */
final class Cublas(driver: Driver) extends AutoCloseable:
  import Cublas.*
  private val arena = Arena.ofShared()

  private object api extends Bindings(library(arena)):
    val create: MethodHandle  = fn("cublasCreate_v2", ADDRESS)
    lazy val getVersion: MethodHandle = fn("cublasGetVersion_v2", ADDRESS, ADDRESS)
    lazy val setWorkspace = fn("cublasSetWorkspace_v2", ADDRESS, JAVA_LONG, JAVA_LONG)
    val destroy: MethodHandle = fn("cublasDestroy_v2", ADDRESS)
    val gemmEx: MethodHandle = fn(
      "cublasGemmEx", ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT,
      JAVA_LONG, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT)
    val gemmBatchedEx: MethodHandle = fn(
      "cublasGemmBatchedEx", ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT,
      JAVA_LONG, JAVA_INT, JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT)

  private def check(what: String, status: Int): Unit =
    if status != 0 then throw CudaError(s"$what failed with cuBLAS status $status", outOfMemory = status == 3)

  private val state = Cublas.State(arena, slot => { driver.bind(); api.create.invokeExact(slot): Int })
  import state.{handle, alpha, zero, one}

  /** Bind one arena-owned work area to the split handle before the budget samples free memory. */
  private[cuda] def workspace(memory: DeviceMemory): Unit =
    val bytes = 4L << 20
    check("cublasSetWorkspace", api.setWorkspace.invokeExact(handle, memory.alloc(bytes).address, bytes): Int)
    // A saved product or attention trial need never call the library during calibration.
    // Enter both library routines while module loads can still affect placement.
    driver.temporary { allocate =>
      val side = 32
      val half = side.toLong * side * 2
      val data = allocate(4 * half)
      val tables = allocate(24)
      driver.zero(data, 4 * half)
      val (x, out) = (data + half, data + 2 * half)
      halfMatmul(data, side, side, x, side, out)
      driver.upload(tables, Array(data.address, x.address, out.address))
      for transpose <- Seq(true, false) do
        batched(Precision.Half, transpose, side, side, side, 1f, tables, side, tables + 8, side, tables + 16, side, 1)
      driver.synchronize()
    }

  /** Routed models also use a float product, even after a saved calibration. */
  private[cuda] def warmFloat(): Unit =
    driver.temporary { allocate =>
      val side = 32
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
    * Products are accumulated in float32, and added to what `out` holds if `adding`.
    */
  def halfMatmul(w: DevPtr, rows: Int, cols: Int, x: DevPtr, n: Int, out: DevPtr, adding: Boolean = false): Unit =
    matmul(Precision.Half, w, rows, cols, x, n, out, adding)

  private[cuda] def floatMatmul(w: DevPtr, rows: Int, cols: Int, x: DevPtr, n: Int, out: DevPtr): Unit =
    matmul(Precision.Single, w, rows, cols, x, n, out, adding = false)

  private def matmul(inputs: Precision, w: DevPtr, rows: Int, cols: Int, x: DevPtr, n: Int, out: DevPtr, adding: Boolean): Unit =
    driver.profiled(inputs.product) {
      driver.aside()
      alpha.set(JAVA_FLOAT, 0, 1.0f)
      // outᵀ (rows × n) = (wᵀ)ᵀ · xᵀ
      check(
        "cublasGemmEx",
        api.gemmEx.invokeExact(handle, Transpose, NoTranspose, rows, n, cols, alpha, w.address, inputs.code, cols, x.address, inputs.code, cols, if adding then one else zero,
          out.address, Single, rows, Compute32F, DefaultAlgorithm): Int,
      )
    }

  /** For each `i < count`: `C_i (m × n) = scale · op(A_i) · B_i`, with `A_i` and `B_i` stored as
    * `inputs` says and `C_i` as float32; products are accumulated in float32. `as`, `bs` and
    * `cs` are device arrays of `count` device pointers.
    */
  def batched(inputs: Precision, transposeA: Boolean, m: Int, n: Int, k: Int, scale: Float, as: DevPtr, lda: Int, bs: DevPtr, ldb: Int, cs: DevPtr, ldc: Int, count: Int): Unit =
    driver.profiled(inputs.batch) {
      driver.aside()
      alpha.set(JAVA_FLOAT, 0, scale)
      check(
        "cublasGemmBatchedEx",
        api.gemmBatchedEx.invokeExact(handle, if transposeA then Transpose else NoTranspose, NoTranspose, m, n, k, alpha, as.address, inputs.code, lda,
          bs.address, inputs.code, ldb, zero, cs.address, Single, ldc, count, Compute32F, DefaultAlgorithm): Int,
      )
    }

  def close(): Unit =
    try
      driver.bind()
      check("cublasDestroy", api.destroy.invokeExact(handle): Int)
    finally arena.close()

object Cublas:
  /** Driver code memory reserved where cuBLAS products can serve attention after readiness.
    * A GTX 1080 Ti (compute capability 6.1) grew by 2097152 bytes, one 2 MiB driver granule,
    * when the library loaded a kernel on a shape its warm-up did not enter. Code memory grows
    * in 2 MiB steps, so reserve three granules: the measured load and two further shapes. */
  val LibraryCodeAllowance: Long = 3L * (2L << 20)

  // A system-wide unversioned name can belong to another installation,
  // even when the matching soname is on the loader path.
  private def library(arena: Arena): java.lang.foreign.SymbolLookup =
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
    val one = arena.allocateFrom(JAVA_FLOAT, 1f)
    private val slot = arena.allocate(ADDRESS)
    private val status = create(slot)
    if status != 0 then throw CudaError(s"cublasCreate failed with cuBLAS status $status", outOfMemory = status == 3)
    val handle = slot.get(ADDRESS, 0)

  private[cuda] def optional(driver: Driver, take: Closing.Acquisition, split: Boolean = false): Option[Cublas] =
    // Prefer cuBLAS beside the selected compiler on mixed-toolkit hosts.
    val _ = driver.target
    Try(take(Cublas(driver))(_.close())).toEither.left.map { error =>
      if split && scallama.DenseLoading.shortage(error) then throw error
      Console.err.println(s"cuBLAS unavailable, large batches will be slower: ${error.getMessage}")
    }.toOption

  /** How the numbers of a matrix are stored: the library's code for it and the bytes of one. */
  enum Precision(private[Cublas] val code: Int, val bytes: Int, private[Cublas] val product: String, private[Cublas] val batch: String):
    case Single extends Precision(Cublas.Single, 4, "cublas_gemm_f32", "cublas_gemm_batched_f32")
    case Half extends Precision(Cublas.Half, 2, "cublas_gemm_f16", "cublas_gemm_batched_f16")

  private val NoTranspose      = 0
  private val Transpose        = 1
  private val Single           = 0  // CUDA_R_32F
  private val Half             = 2  // CUDA_R_16F
  private val Compute32F       = 68 // CUBLAS_COMPUTE_32F
  private val DefaultAlgorithm = -1 // CUBLAS_GEMM_DEFAULT
