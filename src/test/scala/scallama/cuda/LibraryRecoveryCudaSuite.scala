package scallama.cuda

import scallama.{CardSuite, Fixtures, withValue}
import scallama.backend.CpuBackend
import scala.collection.mutable
import scala.util.Using

class LibraryRecoveryCudaSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")

  // These fractions and their products sum exactly even if the reduction order changes.
  private def values(length: Int, seed: Int): Array[Float] =
    Array.tabulate(length)(i => ((i * 7 + i / 11 + seed) % 17 - 8) / 8f)

  test("a zero-byte workspace and refused FP16 products preserve the residual exactly once") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(productsBy = Some("float16")), CpuBackend()) { (gpu, cpu) =>
      val blas = gpu.setup.blas
      assume(blas.nonEmpty, "needs cuBLAS")
      val (m, n, k) = (35, 67, 49)
      val weight = Fixtures.f32Tensor("matrix", m, k, values(m * k, 4))
      val input = values(n * k, 7)
      val residual = values(m * n, 11)
      val expected = residual.clone()
      cpu.matmulAdding(input, n)(cpu.weight(weight), m, expected, cpu.alloc(m * n))
      val (x, y, via) = (gpu.alloc(n * k), gpu.alloc(m * n), gpu.alloc(m * n))
      val w = gpu.weight(weight)
      gpu.write(x, input, input.length)
      // A real zero-workspace algorithm may still succeed. Refuse the call separately
      // to cover the replacement on every toolkit.
      blas.get.workspace(gpu.arena, limit = 0L)
      for status <- Seq(None, Some(3), Some(13), Some(15)) do
        gpu.write(y, residual, residual.length)
        gpu.write(via, Array.fill(m * n)(Float.NaN), m * n)
        val counts = mutable.Map.empty[String, Int]
        def run(): Unit = gpu.matmulAdding(x, n)(w, m, y, via)
        EncoderCounters.counting(counts) {
          status.fold(run())(code => Cublas.refusal.withValue(code)(run()))
        }
        assertEquals(counts.getOrElse("cublas_gemm_f16", 0), 1, clues(status, counts))
        if status.isDefined then assertEquals(counts.getOrElse("fallback_gemm", 0), 1)
        val result = new Array[Float](m * n)
        gpu.read(y, 0, result)
        assertEquals(result.toSeq, expected.toSeq)
    }
  }

  test("the kernel for refused products is loaded while the engine starts, not at the first refusal") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val counts = mutable.Map.empty[String, Int]
    EncoderCounters.counting(counts) {
      Using.resource(CudaBackend(productsBy = Some("float16")))(gpu => assume(gpu.setup.blas.nonEmpty, "needs cuBLAS"))
    }
    assert(counts.getOrElse("fallback_gemm", 0) > 0, clues(counts))
  }

  test("a refused FP32 router keeps a lead smaller than a half step without allocating") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      assume(gpu.setup.blas.isDefined, "needs cuBLAS")
      val (m, n, k) = (256, 131, 2048)
      val weights = new Array[Float](m * k)
      weights(0) = 1f
      weights(k) = 1f + 1f / 8192f
      val tensor = Fixtures.f32Tensor("router", m, k, weights)
      val input = Array.fill(n * k)(1f)
      val expected = Using.resource(CpuBackend()) { cpu =>
        val out = cpu.alloc(n * m)
        cpu.matmul(input, n)(cpu.weight(tensor) -> out)
        out
      }
      val (x, y) = (gpu.alloc(n * k), gpu.alloc(n * m))
      val w = gpu.weight(tensor)
      gpu.write(x, input, input.length)
      gpu.write(y, Array.fill(n * m)(Float.NaN), n * m)
      budget.leave(0)
      val counts = mutable.Map.empty[String, Int]
      EncoderCounters.counting(counts) {
        Cublas.refusal.withValue(13)(gpu.setup.products.router(x.ptr, n, w, y.ptr))
      }
      assertEquals(counts.getOrElse("fallback_gemm", 0), 1)
      val result = new Array[Float](m * n)
      gpu.read(y, 0, result)
      assertEquals(result.toSeq, expected.toSeq)
    }
  }

  test("refused attention products use each head's strides, transpose and scale") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(), CpuBackend()) { (gpu, cpu) =>
      val driver = gpu.setup.driver
      val blas = gpu.setup.blas
      assume(blas.isDefined, "needs cuBLAS")
      val (m, n, k) = (19, 13, 33)
      for transposed <- Seq(true, false); count <- Seq(1, 3) do driver.temporary { alloc =>
        val lda = if transposed then k + 3 else m + 3
        val (ldb, ldc) = (k + 5, m + 7)
        def halves(data: Array[Float]): DevPtr =
          val ptr = alloc(2L * data.length)
          val source = alloc(4L * data.length)
          driver.upload(source, data, data.length)
          val kernels = gpu.setup.kernels
          kernels.convert(kernels.toHalf, source, ptr, data.length.toLong)
          ptr
        val heads = (0 until count).map { h =>
          val w = values(m * k, h)
          val x = values(n * k, h + 3)
          val expected = cpu.alloc(m * n)
          cpu.matmul(x, n)(cpu.weight(Fixtures.f32Tensor("head", m, k, w)) -> expected)
          val a = new Array[Float](lda * (if transposed then m else k))
          val b = new Array[Float](ldb * n)
          for i <- 0 until m; j <- 0 until k do a(if transposed then i * lda + j else j * lda + i) = w(i * k + j)
          for i <- 0 until n do Array.copy(x, i * k, b, i * ldb, k)
          val c = alloc(4L * ldc * n)
          driver.upload(c, Array.fill(ldc * n)(-123f), ldc * n)
          (halves(a), halves(b), c, expected)
        }
        def table(ptrs: Seq[DevPtr]): DevPtr =
          val ptr = alloc(8L * count)
          driver.upload(ptr, ptrs.map(_.address).toArray)
          ptr
        val (as, bs, cs) = (table(heads.map(_._1)), table(heads.map(_._2)), table(heads.map(_._3)))
        Cublas.refusal.withValue(15) {
          blas.get.batched(Cublas.Precision.Half, transposed, m, n, k, 0.5f, as, lda, bs, ldb, cs, ldc, count)
        }
        for (_, _, c, expected) <- heads do
          val found = new Array[Float](ldc * n)
          driver.download(c, found)
          val padded = Array.tabulate(ldc * n)(i => if i % ldc < m then 0.5f * expected(i / ldc * m + i % ldc) else -123f)
          assertEquals(found.toSeq, padded.toSeq)
      }
    }
  }
