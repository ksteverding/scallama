package scallama.backend

import scallama.assertWaited
import java.util.Arrays
import scala.util.{Random, Using}

class CpuBatchSuite extends munit.FunSuite:
  test("batch products and packed encoder spans preserve scalar dot and softmax order") {
    check()
  }

  /** Also called in the module-free JVM of HostAttentionSuite. */
  private[backend] def check(): Unit = Using.resource(CpuBackend()) { cpu =>
    val rng = Random(27062)
    def random(size: Int) = Array.fill(size)(rng.nextGaussian().toFloat)
    for n <- Seq(1, 7, 8, 15, 16, 17, 64, 129); dim <- Seq(3, 12, 64, 77, 128) do
      val rows = 2 * n + 1
      val w = random(rows * dim)
      val x = random(n * dim)
      val result = Array.fill(n * rows + 1)(-0.5f)
      val expected = result.clone()
      for r <- 0 until rows; t <- 0 until n do
        expected(t * rows + r) = CpuBackend.dot(w, r * dim, x, t * dim, dim)
      cpu.matmul(x, n)(CpuBackend.Matrix(w, rows, dim) -> result)
      assertEquals(Arrays.mismatch(result, expected), -1, clues(n, dim))

    val spans = Seq(Span(1, 19, 0), Span(22, 0, 0), Span(22, 2, 0), Span(24, 65, 0))
    val heads = 3
    for dim <- Seq(1, 12, 63, 64, 128) do
      val stride = heads * dim
      val scale = 0.125f
      val q = random(90 * stride)
      val k = random(q.length)
      val v = random(q.length)
      // Force the FP64 retry inside a full group without disturbing other heads.
      q(stride) = Float.MaxValue
      k(stride) = 2f
      k(2 * stride) = 3f
      val result = Array.fill(q.length)(-2f)
      val expected = result.clone()
      for span <- spans; h <- 0 until heads; t <- 0 until span.n do
        val start = span.row0 * stride + h * dim
        val at = start + t * stride
        val scores = Array.tabulate(span.n) { j =>
          val row = start + j * stride
          val dot = CpuBackend.dot(q, at, k, row, dim)
          (if dot.isFinite then dot.toDouble else scallama.dot(q, at, k, row, dim)) * scale
        }
        val top = scores.max
        val exp = scores.map(s => Math.exp(s - top))
        val total = exp.sum
        for d <- 0 until dim do
          expected(at + d) = scallama.sumOf(span.n)(j => exp(j) / total * v(start + j * stride + d)).toFloat
      cpu.encoderAttention(q, k, v, spans, heads, dim, scale, result)
      assertEquals(Arrays.mismatch(result, expected), -1, clues(dim))
  }

  test("a decoder with no room for transposed inputs can still multiply the batch") {
    val reads = java.util.concurrent.atomic.AtomicInteger()
    val heap = HeapMemory(() => if reads.getAndIncrement() < 2 then 0L else 1L << 26, () => fail("optional scratch should not collect"))
    val batch = CpuBatch(heap)
    val n = 32
    val dim = 64
    val w = CpuBackend.Matrix(Array.tabulate(dim)(_.toFloat), 1, dim)
    val x = Array.tabulate(n * dim)(i => i * 0.4f)
    val expected = Array.tabulate(n)(i => CpuBackend.dot(w.data, 0, x, i * dim, dim))
    try
      scallama.loop(4) { _ =>
        val out = new Array[Float](n)
        batch.multiply(x, n, w, out)
        assertEquals(Arrays.mismatch(out, expected), -1)
      }
      // The first two calls had no space. The fourth reused the third's buffer.
      assertEquals(reads.get(), 3)
    finally batch.close()
  }

  test("bias and activations cover the final partial group and leave padding alone") {
    Using.resource(CpuBackend()) { cpu =>
      val dim = 257
      val bias = CpuBackend.Matrix(Array.tabulate(dim)(i => i * 0.025f), 1, dim)
      for rows <- Seq(1, 63, 64, 195) do
        val n = rows * dim
        val x = Array.tabulate(n + 1)(i => (i % 177 - 89) * 0.13f)
        val up = x.reverse
        val biased = x.clone()
        cpu.addBias(biased, bias, rows, dim)
        for i <- 0 until n do x(i) += bias.data(i % dim)
        assertEquals(Arrays.mismatch(biased, x), -1)
        for fn <- Activation.values do
          val activated = biased.clone()
          val gated = biased.clone()
          cpu.activate(activated, n, fn)
          cpu.gated(gated, up, n, fn)
          val expected = x.clone()
          val product = x.clone()
          for i <- 0 until n do
            expected(i) = fn(x(i))
            product(i) = fn.gated(x(i), up(i))
          assertEquals(Arrays.mismatch(activated, expected), -1, clues(fn, n))
          assertEquals(Arrays.mismatch(gated, product), -1, clues(fn, n))
    }
  }

  test("overlapping products of different widths use separate transpose buffers") {
    import java.util.concurrent.{CyclicBarrier, Executors, TimeUnit}
    Using.resources(CpuBackend(), Executors.newVirtualThreadPerTaskExecutor()) { (cpu, threads) =>
      val start = CyclicBarrier(4)
      val checks = (1 to 4).map { id =>
        threads.submit(() => {
          val rng = Random(id)
          def random(size: Int) = Array.fill(size)(rng.nextFloat() - 0.5f)
          val rows = 65
          val n = id * 16 + 1
          start.await(10, TimeUnit.SECONDS)
          for dim <- Seq(128, 64, 256, 12, 128) do
            val w = random(rows * dim)
            val x = random(n * dim)
            val out = new Array[Float](n * rows)
            cpu.matmul(x, n)(CpuBackend.Matrix(w, rows, dim) -> out)
            val expected = Array.tabulate(n * rows)(i => CpuBackend.dot(w, i % rows * dim, x, i / rows * dim, dim))
            assertEquals(Arrays.mismatch(out, expected), -1, clues(id, dim))
          true
        })
      }
      checks.foreach(check => assertWaited(check.get(20, TimeUnit.SECONDS)))
    }
  }
