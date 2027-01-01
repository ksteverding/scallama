package scallama.cuda

import scallama.{CardSuite, Fixtures, Top}
import scala.util.Using

class TopBufferSuite extends CardSuite:
  test("the threshold kernel initializes every downloaded word, even in an all-NaN row") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.Manager { use =>
      val driver = use(Driver())
      val arena = DeviceMemory(driver)
      val _ = use[AutoCloseable](() => arena.release())
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, arena)
      val _ = use[AutoCloseable](() => kernels.unload())
      val rows = 2
      val chunks = 129
      val stride = 512
      val scratch = arena.alloc(rows * (chunks + 1 + stride) * 4L)
      val threshold = scratch.floats(rows.toLong * chunks)
      val found = threshold.floats(rows)
      val maxima = Array.tabulate(chunks)(_.toFloat) ++ Array.fill(chunks)(Float.NaN)
      driver.upload(scratch, maxima, maxima.length)
      val words = Array.fill(rows * stride)(-1)
      driver.upload(found, words)
      kernels.topThreshold.launch(3, rows, 64)(scratch, threshold, found, chunks, 4, stride)
      driver.download(found, words)
      assertEquals(words.count(_ != 0), 0)
      val values = new Array[Float](rows)
      driver.download(threshold, values)
      assertEquals(values.head, 125f)
      assert(values.last.isNaN)
    }.get
  }

  test("one winner retains the earliest index and its original bits across chunk boundaries") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { gpu =>
      for width <- Seq(1, 7, 256, 257, 1024, 1025, 3072, 32001, 151936, 262145, 1048577) do
        val zero = Array.fill(width)(0f)
        zero(0) = -0f
        val tied = Array.fill(width)(-3f)
        tied((width - 1).min(1023)) = Float.PositiveInfinity
        tied(width - 1) = Float.PositiveInfinity
        val last = Array.fill(width)(Float.NaN)
        last(width - 1) = Float.NegativeInfinity
        val mixed = Fixtures.randomVector(width, width)
        if width > 1 then mixed(0) = Float.NaN
        val values = Seq(zero, tied, last, mixed)
        val rows = values :+ Array.fill(width)(Float.NaN)
        val flat = Array.concat(rows*)
        val buf = gpu.alloc(flat.length)
        gpu.write(buf, flat, flat.length)
        val got = gpu.top(buf, rows.size, width, 1)
        for (v, row) <- values.zipWithIndex do
          val want = Top.of(v, 1)
          assert(got(row).complete, clues(width, row))
          assertEquals(got(row).indices.toList, want.indices.toList, clues(width, row))
          assertEquals(got(row).values.map(floatBits).toList, want.values.map(floatBits).toList, clues(width, row))
        assert(!got.last.complete && got.last.indices.isEmpty, clues(width))
    }
  }

  private def floatBits(value: Float): Int = java.lang.Float.floatToRawIntBits(value)
