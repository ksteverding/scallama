package scallama.properties

import scallama.Fixtures
import scallama.cuda.{CudaBackend, TopRowsScratchFixture}
import scallama.sampling.{Sampler, SamplingParams}
import scala.util.Using

/** CPU top-row properties and CUDA regressions. */
class TopRowsPropertySuite extends PropertySuite:
  checkAll("every property of the processor's top rows, in one pass over the cases", TopRowsTarget, 100, 4, 24)

  test("device top rows do not reuse a stale threshold after a NaN chunk") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { gpu =>
      val width = 512
      val split = width / 2
      val buf = gpu.alloc(width)
      val prime = new Array[Float](width)
      prime(0) = 4f
      prime(split) = 3f
      gpu.write(buf, prime, width)
      assertEquals(gpu.top(buf, 1, width, 2).head.indices.toList, List(0, split))

      val row = Array.tabulate(width)(i => if i >= split then Float.NaN else 0f)
      row(0) = 2f
      row(1) = 1f
      gpu.write(buf, row, width)
      // A complete finite top is usable, as is an explicit rejection at the top-row boundary.
      val top =
        try Some(gpu.top(buf, 1, width, 2).head)
        catch case _: IllegalArgumentException => None
      top.foreach { ranked =>
        assertEquals(ranked.indices.toList, List(0, 1))
        assertEquals(ranked.values.toList, List(2f, 1f))
      }
    }
  }

  test("growing device top rows retires superseded scratch") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val (small, grown, closed) = TopRowsScratchFixture.liveBlocks()
    assert(grown <= small, clues(small, grown))
    assertEquals(closed, 0)
  }

  test("an unusable gather preserves the other row's top tokens") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { gpu =>
      val width = 512
      val logits = Array.fill(width)(Float.NaN) ++ Array.fill(width)(0f)
      logits(0) = 1f
      logits(width + 17) = 3f
      logits(width + 400) = 5f
      val buf = gpu.alloc(logits.length)
      gpu.write(buf, logits, logits.length)

      val rows = gpu.top(buf, 2, width, 2)
      assertEquals(rows(1).indices.toList, List(400, 17))
      assertEquals(rows(1).values.toList, List(5f, 3f))
      val sampler = Sampler(SamplingParams(topK = 2))
      val _ = intercept[IllegalArgumentException](sampler.sample(rows(0)))
    }
  }

  test("an overflowing greedy row keeps its finite winner beside a top-two lane") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { gpu =>
      val width = 512
      val logits = new Array[Float](2 * width)
      logits(0) = 5f
      logits(1) = Float.NaN
      logits(width + 7) = 2f
      logits(width + 300) = 3f
      val buf = gpu.alloc(logits.length)
      gpu.write(buf, logits, logits.length)

      val rows = gpu.top(buf, 2, width, 2)
      val winner = Sampler(SamplingParams.Greedy).sample(rows(0))
      assertEquals(winner, 0)
      assertEquals(logits(winner), 5f)
      assertEquals(rows(1).indices.toList, List(300, 7))
      assertEquals(rows(1).values.toList, List(3f, 2f))
    }
  }

  test("underfill keeps the greedy winner and overflow keeps the first real negative infinity") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { gpu =>
      val width = 512
      val logits = Array.fill(width)(Float.NaN) ++ Array.fill(width)(Float.NegativeInfinity)
      logits(0) = 5f
      logits(width) = 5f
      logits(width + 1) = Float.NaN
      val buf = gpu.alloc(logits.length)
      gpu.write(buf, logits, logits.length)

      val rows = gpu.top(buf, 2, width, 2)
      assertEquals(rows(0).indices.toList, List(0))
      assertEquals(rows(0).values.toList, List(5f))
      assertEquals(Sampler(SamplingParams.Greedy).sample(rows(0)), 0)
      assertEquals(rows(1).indices.toList, List(0, 2))
      assertEquals(rows(1).values.toList, List(5f, Float.NegativeInfinity))
    }
  }
