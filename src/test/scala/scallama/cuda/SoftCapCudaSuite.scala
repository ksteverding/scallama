package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.{CpuBackend, KvCacheType}
import scallama.backend.SoftCapAttentionSuite.{Cap, Shape, attend, expected}
import scala.concurrent.duration.Duration
import scala.util.Using

/** Soft-capped attention scores on the device: every way a span's attention is computed
  * (row by row, the kernel for batches, batched products, the exact kernel, the 8-bit cache)
  * is compiled with the model's cap and held against the formula, for a decode row and for
  * a batch, with a window and without, on heads of Gemma 2's sizes and a narrow one.
  */
class SoftCapCudaSuite extends CardSuite:
  // The first backend with a cap compiles the scoring kernels anew.
  override val cardLimit: Duration = Duration(5, "min")

  private val shapes = Seq(
    Shape(heads = 8, kvHeads = 4, headDim = 256, positions = 700, rows = 1),
    Shape(heads = 8, kvHeads = 4, headDim = 256, positions = 700, rows = 40),
    Shape(heads = 16, kvHeads = 8, headDim = 128, positions = 300, rows = 1),
    Shape(heads = 16, kvHeads = 8, headDim = 128, positions = 300, rows = 24),
    Shape(heads = 4, kvHeads = 2, headDim = 64, positions = 150, rows = 3),
  )
  private val windows = Seq(Int.MaxValue, 100)

  private val expectedCache = scala.collection.mutable.HashMap.empty[(Shape, Int, Option[Float]), Array[Float]]
  private def cachedExpected(shape: Shape, window: Int, cap: Option[Float]): Array[Float] =
    expectedCache.getOrElseUpdate((shape, window, cap), expected(shape, window, cap))

  private def check(name: String, tolerance: Double)(open: Option[Float] => CudaBackend): Unit =
    test(s"$name bends scores to the model's cap"):
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(open(Some(Cap))) { capped =>
        for shape <- shapes; window <- windows do
          val wanted = cachedExpected(shape, window, Some(Cap))
          val got    = attend(capped, shape, window, Some(Cap))
          assert(Fixtures.relativeError(got, wanted) < tolerance, clues(shape, window, Fixtures.relativeError(got, wanted)))
          // The fixture tells a capped answer from one that is not: an order of magnitude apart.
          assert(Fixtures.relativeError(cachedExpected(shape, window, None), wanted) > 10 * tolerance, clues(shape, window))
      }

  for way <- Seq("rows", "kernel", "products") do
    check(s"attention by $way", 2e-2)(cap => CudaBackend(attentionBy = Some(way), scoreCap = cap))
  check("the engine's own choice of way", 2e-2)(cap => CudaBackend(scoreCap = cap))
  check("exact attention", 1e-4)(cap => CudaBackend(exact = true, scoreCap = cap))
  check("attention on the 8-bit cache", 5e-2)(cap => CudaBackend(kvCacheType = KvCacheType.Q8, scoreCap = cap))

  // Heads of 32 are read by the 8-bit kernel of a block a query head (kv_q8.cu, kv_q8_paged.cu),
  // wider ones by the kernel of a block a key head (kv_q8_heads.cu).
  private val narrow = Shape(heads = 4, kvHeads = 2, headDim = 32, positions = 300, rows = 1)

  test("the 8-bit kernel that reads by position bends scores to the model's cap"):
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8, scoreCap = Some(Cap))) { capped =>
      for window <- windows do
        val wanted = cachedExpected(narrow, window, Some(Cap))
        val error = Fixtures.relativeError(attend(capped, narrow, window, Some(Cap)), wanted)
        assert(error < 5e-2, clues(window, error))
        assert(Fixtures.relativeError(cachedExpected(narrow, window, None), wanted) > 0.5, clues(window))
    }

  /** The same over a cache in pages, read through the table of its pages with no copy
    * (`direct` says for which shapes that is so, and the backend's count of such rows is
    * held to it): the paged entry points of the kernels are compiled from the same files with
    * the same cap, and are other entry points.
    */
  private def checkPaged(name: String, tolerance: Double, among: Seq[Shape], direct: Shape => Boolean)(open: Option[Float] => CudaBackend): Unit =
    test(s"$name over pages bends scores to the model's cap"):
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(open(Some(Cap))) { capped =>
        for shape <- among; window <- windows do
          val wanted = cachedExpected(shape, window, Some(Cap))
          val before = capped.pagedAttentionUsage.directRows
          val got    = attend(capped, shape, window, Some(Cap), paged = true)
          val read   = capped.pagedAttentionUsage.directRows - before
          assert(Fixtures.relativeError(got, wanted) < tolerance, clues(shape, window, Fixtures.relativeError(got, wanted)))
          assert(Fixtures.relativeError(cachedExpected(shape, window, None), wanted) > 10 * tolerance, clues(shape, window))
          if direct(shape) then assertEquals(read, shape.rows.toLong, clues(shape, window, "rows read through the page table"))
      }

  private val wide = shapes.filter(_.headDim >= 64)
  /** Whether the device has the kernel for batches (`attention.cu`: compute capability 8.0 on).
    * Without it a batch is gathered into one piece and read so: the answer is held to the
    * formula all the same, and no row of it is counted as read through the table. A decode row
    * is still read through the table there, by the kernel that reads whole rows.
    */
  private lazy val hasBatchKernel = Using.resource(new Driver())(_.hasAsyncCopies)
  // A decode row by the kernel that reads whole rows (attention_paged.cu).
  checkPaged("attention row by row", 2e-2, wide.filter(_.rows == 1), _ => true)(cap => CudaBackend(attentionBy = Some("rows"), pagedAttentionBy = Some("direct"), scoreCap = cap))
  // A decode row and a batch by the kernel for batches (attend_*_paged_rows, attend_*_paged).
  checkPaged("attention by the kernel for batches", 2e-2, wide.filter(shape => shape.rows == 1 || shape.rows > 8), shape => shape.rows == 1 || hasBatchKernel)(cap => CudaBackend(attentionBy = Some("kernel"), pagedAttentionBy = Some("direct"), scoreCap = cap))
  // A decode row of the 8-bit cache, a block a key head and (heads of 32) a block a query head.
  checkPaged("attention on the 8-bit cache", 5e-2, wide.filter(_.rows == 1) :+ narrow, _ => true)(cap => CudaBackend(kvCacheType = KvCacheType.Q8, pagedAttentionBy = Some("direct"), scoreCap = cap))

  test("kernels without a cap are the ones they were: an uncapped backend agrees with the uncapped formula"):
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { plain =>
      for shape <- shapes do
        assert(Fixtures.relativeError(attend(plain, shape, Int.MaxValue, None), cachedExpected(shape, Int.MaxValue, None)) < 2e-2, clues(shape))
    }

  test("a backend serves the cap its kernels were compiled with, and no other"):
    assume(Fixtures.hasCuda, "needs CUDA")
    val shape = shapes.last
    Using.resource(CudaBackend()) { plain =>
      intercept[IllegalArgumentException](attend(plain, shape, Int.MaxValue, Some(Cap)))
    }
    Using.resource(CudaBackend(scoreCap = Some(Cap))) { capped =>
      intercept[IllegalArgumentException](attend(capped, shape, Int.MaxValue, None))
      intercept[IllegalArgumentException](attend(capped, shape, Int.MaxValue, Some(2 * Cap)))
    }

  test("the CPU backend takes the cap with each call"):
    val shape = shapes.last
    assert(Fixtures.relativeError(attend(CpuBackend(), shape, 100, Some(Cap)), expected(shape, 100, Some(Cap))) < 1e-5)
