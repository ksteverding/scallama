package scallama.cpu

import java.lang.foreign.Arena
import scala.util.Using
import scallama.{ExpertFixture, Fixtures}
import scallama.backend.{Activation, CpuBackend, ExpertGating, ExpertRouting, Routes, Routing}
import scallama.backend.CpuBackend.ExpertSet
import scallama.gguf.GgmlType

/** Processor only. Anonymous GGUF blocks, with rows that have two, one and zero misses. */
class ExpertSplitSuite extends munit.FunSuite:
  for (format, dim, hidden) <- Seq((GgmlType.MXFP4, 96, 160), (GgmlType.F32, 7, 11)) do
    test(s"NemoChonk's $format misses give one unweighted latent result per slot in routing order") {
      Using.resource(Arena.ofShared()) { arena =>
        val count = 4
        val up = ExpertFixture.quantized("up", IArray(count, hidden, dim), format, 107, arena)
        val down = ExpertFixture.quantized("down", IArray(count, dim, hidden), format, 108, arena)
        val set = ExpertSet(up, up, down, ungated = true)
        assertEquals(set.matrices, Seq(up, down))
        val x = Fixtures.randomVector(3 * dim, 130, 12f)
        val picks = Routes(Array(0, 1, 3, 2, 0, 2), Array(0.7f, 0.3f, 0f, 1f, 0.4f, 0.6f))
        val split = ExpertSplit(picks, 3, _ < 2)
        assertEquals(split.cold.toList, List(2, 3, 5))
        // Ask the reference for each expert alone, giving it the whole share.
        val expected = Using.resource(CpuBackend()) { cpu =>
          val bias = CpuBackend.Matrix(new Array[Float](count), 1, count)
          split.cold.flatMap { slot =>
            val scores = Array.tabulate(count)(e => if e == picks.experts(slot) then 1f else 0f)
            val at = slot / split.used * dim
            val out = cpu.alloc(dim)
            cpu.nemoOps.get.experts(x.slice(at, at + dim), scores, 1, up, down, bias, 1, ExpertRouting(ExpertGating.Sigmoid), out, minimum = 0.0)
            out
          }
        }
        val modes = if format == GgmlType.MXFP4 then ExpertArithmetic.values.toSeq else Seq(ExpertArithmetic.Float32)
        // Split a row across jobs, then let both uses of expert 2 share the same rows of weights.
        for mode <- modes; (batch, used, workers) <- Seq((1, 1, 1), (3, 2, 2)) do
          Using.resource(ExpertKernel(set, batch, used, workers, arithmetic = mode)) { kernel =>
            val actual = split.products(kernel, set, x)
            val error = Fixtures.relativeError(actual, expected)
            assert(error < (if mode == ExpertArithmetic.Float32 then 1e-5 else 0.025), clues(mode, batch, error))
            val weighted = new Array[Float](x.length)
            for (slot, i) <- split.cold.zipWithIndex; j <- 0 until dim do
              weighted(slot / split.used * dim + j) += picks.weights(slot) * actual(i * dim + j)
            assertEquals(split.compute(kernel, set, x, Activation.Linear).toSeq, weighted.toSeq)
          }
      }
    }

  test("mixed rows keep the original shares and agree with the reference FFN") {
    Using.resource(Arena.ofShared()) { arena =>
      val width = 256
      val scores = Vector(Vector(2f, 3f, 0f, 0f), Vector(0f, 0f, 2f, 3f), Vector(3f, 0f, 2f, 0f))
      val rows = scores.size
      val count = 4
      def matrix(name: String, t: GgmlType, seed: Int) = ExpertFixture.quantized(name, IArray(count, width, width), t, seed, arena)
      val set = ExpertSet(matrix("gate", GgmlType.Q4_K, 71), matrix("up", GgmlType.Q4_K, 72), matrix("down", GgmlType.Q6_K, 73))
      val x = Fixtures.randomVector(rows * width, 41, 0.2f)
      for r <- 0 until rows; col <- 0 until rows do x(r * width + col) = if r == col then 1f else 0f
      val learned = Fixtures.f32Tensor("router", count, width, Array.tabulate(count * width) { i =>
        if i % width < rows then scores(i % width)(i / width) else 0f
      })
      val picks = Routing.select(scores.flatten.toArray, rows, count, 2)
      val expected = Using.resource(CpuBackend()) { cpu =>
        val out = cpu.alloc(x.length)
        cpu.expertFfn(x, rows, cpu.weight(learned), set, 2, Activation.Silu, out)
        out
      }
      // One job a row, one for all rows, and one for the first two of the three.
      for together <- Seq(1, 8, 2) do Using.resource(ExpertKernel(set, together, 2, 2)) { kernel =>
        for hot <- Seq(Set(0, 1), Set.empty[Int], (0 until count).toSet) do
          val split = ExpertSplit(picks, rows, hot)
          val mixed = split.compute(kernel, set, x, Activation.Silu)
          for slot <- split.resident do
            val at = slot / 2 * width
            val y = new Array[Float](width)
            kernel.add(set, picks.experts(slot), picks.weights(slot), x.slice(at, at + width), Activation.Silu, y)
            for i <- y.indices do mixed(at + i) += y(i)
          assert(Fixtures.relativeError(mixed, expected) < 1e-5, clues(hot))
        val split = ExpertSplit(picks, rows, Set(0, 1))
        assertEquals(split.resident.toList, List(0, 1, 4))
        assertEquals(split.cold.toList, List(2, 3, 5))
      }
      Using.resource(ExpertKernel(set, 1, 1, 2)) { narrow =>
        val allCold = ExpertSplit(picks, rows, _ => false)
        assert(Fixtures.relativeError(allCold.compute(narrow, set, x, Activation.Silu), expected) < 1e-5)
      }
    }
  }

  test("the crossover follows measured rates and distinct cold experts at this layer") {
    def split(ids: Int*) = ExpertSplit(Routes(ids.toArray, Array.fill(ids.size)(0.5f)), ids.size / 2, _ == 0)
    val shared = split(0, 1, 0, 1, 0, 1, 0, 1)
    val diverse = split(0, 1, 0, 2, 0, 3, 0, 4)
    assert(!shared.onProcessor(100, 30, 10, false))
    assert(shared.onProcessor(100, 41, 10, false))
    assert(diverse.onProcessor(100, 30, 10, false))
    assert(shared.onProcessor(100, 1, 100, true))
    assert(!split(1, 2).onProcessor(100, 1, 100, false))
    assert(split(1, 2).onProcessor(100, 100, 1, false))
    assert(split(1, 2).onProcessor(100, 1, 100, true))
  }

  test("the fastest exact team wins within ten percent of the best direct integer team") {
    import ExpertArithmetic.{Float32, Q8}
    import ExpertTrial.Rate
    val rates = Seq(Rate(Float32, 8, 27.1), Rate(Float32, 32, 46.7), Rate(Q8, 8, 46.5), Rate(Q8, 32, 49.1))
    assertEquals(ExpertTrial.choose(rates, None), rates(1))
    assertEquals(ExpertTrial.choose(rates, Some(Q8)), rates(3))
    assertEquals(ExpertTrial.choose(rates.take(1) ++ rates.drop(2), None), rates(3))
    assertEquals(ExpertTrial.choose(Seq(Rate(Float32, 1, 9), Rate(Q8, 2, 10)), None).kernel, Float32)
  }

  test("only eight-bit expert inputs let an automatic trial trade precision for speed") {
    import ExpertArithmetic.{Float32, Q8}
    import ExpertTrial.Rate
    val rates = Seq(Rate(Float32, 8, 31.9), Rate(Q8, 8, 40.1))
    def choice(wide: Boolean) = ExpertTrial.choose(rates, ExpertTrial.automatic(wide)).kernel
    assertEquals(Seq(false, true).map(choice), Seq(Q8, Float32))
  }

  test("the load trial reads shared GGUF blocks for each direct candidate") {
    Using.resource(Arena.ofShared()) { arena =>
      def tensor(seed: Int) = ExpertFixture.quantized("trial", IArray(8, 256, 256), GgmlType.Q4_K, seed, arena)
      val set = ExpertSet(tensor(1), tensor(2), tensor(3))
      for kind <- Seq(ExpertArithmetic.Float32, ExpertArithmetic.Q8) do
        val rate = ExpertTrial.measure(Vector(set), 3, Some(kind))
        assertEquals(rate.kernel, kind)
        assert(rate.bandwidth > 0 && rate.workers <= Runtime.getRuntime.availableProcessors())
      val other = set.copy(down = ExpertFixture.quantized("down", IArray(8, 256, 256), GgmlType.Q8_0, 4, arena))
      assert(!ExpertTrial.canQuantize(other))
      intercept[IllegalArgumentException](ExpertTrial.measure(Vector(other), 2, Some(ExpertArithmetic.Q8)))
    }
  }
