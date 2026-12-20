package scallama.backend

import scallama.Fixtures.{f32Tensor, relativeError}
import scallama.model.{Input, SlidingWindowFixture, Transformer}
import scala.util.Using

class GptOssLayersSuite extends munit.FunSuite:
  test("G12-001 borrowed attention preserves logits for a turned output matrix") {
    import SlidingWindowFixture.{context, modelFile, tokens}
    val inputs = Input.tokens(tokens(5, 1))
    Using.resource(CpuBackend()) { cpu =>
      val expected = modelFile(17)(file => Transformer(cpu, file, maxBatch = 8).newSession(context).eval(inputs))
      modelFile(17, turned = Some("blk.3.attn_output.weight")) { file =>
        // The loader takes a turned output matrix: a refusal here would be a regression.
        val actual = Transformer(cpu, file, maxBatch = 8).newSession(context).eval(inputs)
        assert(relativeError(actual, expected) < 1e-5)
      }
    }
  }

  test("biased router and expert projections, both SwiGLU clamps, singleton and shared routes") {
    Using.resource(CpuBackend()) { cpu =>
      val width = 8
      def diagonal(f: Int => Int) =
        val values = Array.tabulate(2 * width * width)(i => if i / width % width == i % width then f(i / (width * width)).toFloat else 0f)
        f32Tensor("expert", 16, 8, values).copy(shape = IArray(2, width, width))
      val router = cpu.weight(f32Tensor("router", 2, width, new Array[Float](16)))
      def bias(f: (Int, Int) => Int) = cpu.weight(f32Tensor("bias", 2, width, Array.tabulate(16)(i => f(i / width, i % width).toFloat)))
      val offsets = ExpertBias(cpu.weight(f32Tensor("router.bias", 1, 2, Array(0f, 1f))),
        bias((_, j) => 9 - j), bias((e, j) => -10 + 2 * j + e), bias((e, j) => j - 2 * e))
      val set = cpu.experts(diagonal(_ + 1), diagonal(_ => 1), diagonal(_ + 1), 2, Some(offsets))
      val expected = Seq(-37.30322735, -45.19573546, -45.68921981, -20.84764648, 12.77263441, 49.31765692, 85.86267942, 100.32460952)
      for n <- Seq(1, 2) do
        val in = Array.tabulate(n * width)(i => (i % width - 3).toFloat)
        cpu.expertFfn(in, n, router, set, 2, Activation.GptOss, in)
        in.indices.foreach(i => assertEqualsDouble(in(i), expected(i % width), 1e-5))
      // With one route the router bias must select the second expert even though both
      // unshifted logits are zero. Its down bias is independent of the mixture weight.
      val one = Array.tabulate(width)(i => (i - 3).toFloat)
      cpu.expertFfn(one, 1, router, set, 1, Activation.GptOss, one)
      val second = Seq(-37.783144284, -48.947023310, -49.989929837, -22.999118586, 15.999906257, 58.999625026, 101.999343796, 116.999250053)
      one.indices.foreach(i => assertEqualsDouble(one(i), second(i), 1e-5))
      // A zero-biased ordinary SiLU block also runs through both the mapped and decoded paths.
      val zero = bias((_, _) => 0)
      val unbiased = set.copy(bias = None)
      val zeros = set.copy(bias = Some(ExpertBias(cpu.weight(f32Tensor("router.bias", 1, 2, Array(0f, 0f))), zero, zero, zero)))
      val in = Array.tabulate(width)(_.toFloat - 3)
      def result(set: cpu.Experts) =
        val out = cpu.alloc(width)
        cpu.expertFfn(in, 1, router, set, 2, Activation.Silu, out)
        out.toSeq
      assertEquals(result(zeros), result(unbiased))
    }
  }

  test("a per-query-head sink participates in the softmax with zero value") {
    Using.resource(CpuBackend()) { cpu =>
      val cache = cpu.kvCache(KvLayout.dense(2, Seq(1)))
      cpu.kvStore(cache, 0, Span(0, 2, 0), Array(1f, 2f), Array(3f, 5f))
      def attend(sinks: Option[Array[Float]], window: Int = 2) =
        val out = cpu.alloc(2)
        val weight = sinks.map(values => cpu.weight(f32Tensor("sinks", 1, 2, values)))
        cpu.attention(Array(1f, 1f), cache, 0, Span(0, 1, 1), 2, 1, 1, 1f, window, out, weight)
        out.toSeq
      assertEquals(attend(Some(Array.fill(2)(Float.NegativeInfinity))), attend(None))
      assertEquals(attend(Some(Array.fill(2)(Float.PositiveInfinity))), Seq(0f, 0f))
      for (value, sink) <- attend(Some(Array(-2f, 4f))).zip(Seq(-2, 4)) do
        val expected = (3 * math.exp(1) + 5 * math.exp(2)) / (math.exp(1) + math.exp(2) + math.exp(sink))
        assertEqualsDouble(value, expected, 5e-7)
      assertEquals(attend(Some(Array(2f, 2f)), window = 1), Seq(2.5f, 2.5f))
    }
  }

  test("uniform values retain their mean over 2082 keys with a per-head sink") {
    Using.resource(CpuBackend()) { cpu =>
      val n = 2082
      val cache = cpu.kvCache(KvLayout.dense(n, Seq(1)))
      cpu.kvStore(cache, 0, Span(0, n, 0), Array.fill(n)(0f), Array.fill(n)(127f))
      val sinks = Array(Float.NegativeInfinity, math.log(n).toFloat, Float.PositiveInfinity)
      val bias = cpu.weight(f32Tensor("sinks", 1, sinks.length, sinks))
      val out = cpu.alloc(sinks.length)
      cpu.attention(Array.fill(sinks.length)(1f), cache, 0, Span(0, 1, n - 1), sinks.length, 1, 1, 1f, n, out, Some(bias))
      for (actual, sink) <- out.zip(sinks) do
        assertEqualsDouble(actual, 127.0 * n / (n + math.exp(sink)), 0.0002)
    }
  }
