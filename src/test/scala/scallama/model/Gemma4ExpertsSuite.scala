package scallama.model

import java.lang.foreign.ValueLayout
import scala.util.{Random, Using}
import scallama.{ExpertFixture, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Activation, CpuBackend, Routes}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}

/** Gemma 4 26B's layers, made up small: experts whose gate and up matrices are one tensor, a
  * factor per expert of what its down matrix puts out, a router with a scale of its input, a
  * dense block beside the experts, and a global layer without a value projection. The engine
  * on the processor is held to a forward pass written here after llama.cpp's graph
  * (`src/models/gemma4.cpp` and `build_moe_ffn` in `src/llama-graph.cpp`), for one token, which
  * attention gives back its own values.
  */
class Gemma4ExpertsSuite extends munit.FunSuite:
  import Gemma4ExpertsSuite.*

  test("a fused gate and up tensor gives what the two matrices stored apart give") {
    val gateUp = ExpertFixture.quantized("gate_up", IArray(Experts, 2 * Hidden, Dim), GgmlType.Q4_K, 1)
    val down   = ExpertFixture.quantized("down", IArray(Experts, Dim, Hidden), GgmlType.Q5_1, 2)
    val rows   = Dequant.all(gateUp)
    // Each expert's first `Hidden` rows are its gate, the next its up matrix.
    def half(second: Boolean) = scallama.Fixtures.f32Tensor("half", 1, rows.length / 2, Array.tabulate(rows.length / 2) { i =>
      val (e, at) = (i / (Hidden * Dim), i % (Hidden * Dim))
      rows(e * 2 * Hidden * Dim + (if second then Hidden * Dim else 0) + at)
    }).copy(shape = IArray(Experts, Hidden, Dim))
    val x = scallama.Fixtures.randomVector(2 * Dim, 3)
    val router = scallama.Fixtures.f32Tensor("router", Experts, Dim, scallama.Fixtures.randomVector(Experts * Dim, 4))
    Using.resource(CpuBackend()) { cpu =>
      // Every expert of every row, so that the split of each, the last too, shows.
      def run(set: cpu.Experts) =
        val out = new Array[Float](2 * Dim)
        cpu.expertFfn(x, 2, cpu.weight(router), set, Experts, Activation.Gelu, out)
        out
      val fused = run(cpu.fusedExperts(gateUp, down, Experts, None))
      val apart = run(cpu.experts(half(false), half(true), down, Experts))
      assertEquals(fused.toSeq, apart.toSeq)
      val swapped = run(cpu.experts(half(true), half(false), down, Experts))
      assert(fused.indices.exists(i => Math.abs(fused(i) - swapped(i)) > 1e-3f), "the halves make no difference: the test tells nothing")
    }
  }

  test("each expert's factor multiplies what its down matrix puts out") {
    val gateUp  = ExpertFixture.quantized("gate_up", IArray(Experts, 2 * Hidden, Dim), GgmlType.Q4_K, 5)
    val down    = ExpertFixture.quantized("down", IArray(Experts, Dim, Hidden), GgmlType.Q5_1, 6)
    val factors = IArray.tabulate(Experts)(e => 0.5f + e * 0.25f)
    val values  = Dequant.all(down)
    val scaled  = scallama.Fixtures.f32Tensor("scaled", 1, values.length, Array.tabulate(values.length)(i => values(i) * factors(i / (Dim * Hidden))))
      .copy(shape = IArray(Experts, Dim, Hidden))
    val x = scallama.Fixtures.randomVector(Dim, 7)
    Using.resource(CpuBackend()) { cpu =>
      // Every expert, each with its own share, so that a factor shows wherever it is.
      val routes = Routes(Array.range(0, Experts), Array.tabulate(Experts)(e => (e + 1) / 10f))
      def run(set: cpu.Experts) =
        val out = new Array[Float](Dim)
        Using.resource(scallama.cpu.ExpertKernel(set, 1, Experts))(_.layer(set, x, 1, routes, Activation.Gelu, out))
        val viaCache = new Array[Float](Dim)
        cpu.expertFfn(x, 1, cpu.weight(scallama.Fixtures.f32Tensor("router", Experts, Dim, Array.tabulate(Experts * Dim)(i => if i % Dim == 0 then (i / Dim).toFloat else 0f))),
          set, Experts, Activation.Gelu, viaCache)
        (out, viaCache)
      val (kernel, cache) = run(cpu.fusedExperts(gateUp, down, Experts, Some(factors)))
      val (kernelRef, cacheRef) = run(cpu.fusedExperts(gateUp, scaled, Experts, None))
      for (got, want) <- Seq(kernel -> kernelRef, cache -> cacheRef); i <- 0 until Dim do
        assertEqualsFloat(got(i), want(i), 1e-4f * (1f + Math.abs(want(i))), clues(i))
    }
  }

  test("two layers of Gemma 4 26B's kind give llama.cpp's logits on the processor") {
    val weights = Fixture(Random(11))
    MadeUpGguf.withFile(weights.metadata, weights.tensors) { file =>
      val model   = Transformer(CpuBackend(), file)
      val session = model.newSession(8)
      for token <- Seq(3, 6) do
        session.truncate(0): Unit
        val got  = session.eval(Input.tokens(Array(token)))
        val want = weights.reference(token, Variant.AsLlamaCpp)
        for v <- 0 until Vocabulary do assertEqualsDouble(got(v).toDouble, want(v), 2e-3, clues(token, v, got.toSeq, want.toSeq))
    }
  }

  test("each of the layout's rules moves the logits of the made-up model, so the test above holds the engine to all of them") {
    val weights = Fixture(Random(11))
    val right   = weights.reference(3, Variant.AsLlamaCpp)
    for variant <- Variant.values.filter(_ != Variant.AsLlamaCpp) do
      val wrong = weights.reference(3, variant)
      assert(right.indices.map(v => Math.abs(right(v) - wrong(v))).max > 0.05, clues(variant, right.toSeq, wrong.toSeq))
  }

  test("a router input gain of either sign gives llama.cpp's logits, and one too small for the folded router is refused by name") {
    val flipped = Fixture(Random(11), gains => gains.zipWithIndex.map((g, c) => if c % 3 == 0 then -g else g))
    MadeUpGguf.withFile(flipped.metadata, flipped.tensors) { file =>
      val got  = Transformer(CpuBackend(), file).newSession(8).eval(Input.tokens(Array(3)))
      val want = flipped.reference(3, Variant.AsLlamaCpp)
      for v <- 0 until Vocabulary do assertEqualsDouble(got(v).toDouble, want(v), 2e-3, clues(v, got.toSeq, want.toSeq))
    }
    val tiny = Fixture(Random(11), gains => gains.updated(5, 1e-42f))
    MadeUpGguf.withFile(tiny.metadata, tiny.tensors) { file =>
      val error = intercept[IllegalArgumentException](Transformer(CpuBackend(), file))
      assert(error.getMessage.contains("blk.0.pre_ffw_norm_2.weight"), error.getMessage)
    }
  }

  for part <- Seq("post_ffw_norm_1", "post_ffw_norm_2") do
    test(s"the gain $part has the width of the row added to the residual"):
      val weights = Fixture(Random(11))
      val name = s"blk.0.$part.weight"
      val changed = weights.tensors.map(t => if t.name == name then Tensor(name, Seq(Dim - 1)) else t)
      val error = intercept[IllegalArgumentException](DecoderLoad.loadDecoder(weights.metadata, changed))
      assert(error.getMessage.contains(name), error.getMessage)

  test("factors beside experts whose gate and up matrices are apart are refused by name, because nothing multiplies by them") {
    val weights = Fixture(Random(11))
    val apart = weights.tensors.flatMap { t =>
      if !t.name.endsWith(".ffn_gate_up_exps.weight") then Seq(t)
      else Seq("ffn_gate_exps", "ffn_up_exps").map(part => Tensor(t.name.replace("ffn_gate_up_exps", part), Seq(Experts, Hidden, Dim)))
    }
    val error = intercept[IllegalArgumentException](DecoderLoad.loadDecoder(weights.metadata, apart))
    assert(error.getMessage.contains("the file has a factor, blk.0.ffn_"), error.getMessage)
  }

  test("the scratch of a pass counts the experts' own row of the model's width") {
    val weights = Fixture(Random(11))
    MadeUpGguf.withFile(weights.metadata, weights.tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      def scratch(rows: Int) = DeviceNeeds(file, None, config, rows, 8, _ => 0L).scratch
      import config.*
      assertEquals(scratch(2) - scratch(1), 4L * (3L * dim + 2L * qDim + 2L * kvDim + 2L * ffnDim))
    }
  }

  test("down matrices of experts with factors are counted as the Q8_0 the card holds them in, or as stored where that is larger") {
    val factors = Tensor("blk.0.ffn_down_exps.scale", Seq(Experts), f32 = Seq.fill(Experts)(1f))
    for (stored, extra, held) <- Seq((GgmlType.Q6_K, Nil, GgmlType.Q6_K), (GgmlType.Q6_K, Seq(factors), GgmlType.Q8_0),
        (GgmlType.F16, Seq(factors), GgmlType.F16)) do
      val down = ExpertFixture.quantized("blk.0.ffn_down_exps.weight", IArray(Experts, Dim, Dim), stored, 8)
      val tensor = Tensor(down.name, down.shape.toSeq, down.tpe, raw = down.data.toArray(ValueLayout.JAVA_BYTE).toSeq)
      MadeUpGguf.withFile(Nil, tensor +: extra) { file =>
        assertEquals(DeviceNeeds.expertsOnDevice(file)(file.tensor(down.name)), held.byteSize(down.elems), clues(stored, held))
      }
  }

  test("a router stored as F16 beside a fused gate and up tensor is counted as the F32 the card holds it in") {
    val weights = Fixture(Random(11))
    def half(t: Tensor) =
      val bytes = java.nio.ByteBuffer.allocate(2 * t.f32.size).order(java.nio.ByteOrder.LITTLE_ENDIAN)
      t.f32.foreach(v => bytes.putShort(java.lang.Float.floatToFloat16(v)))
      t.copy(tpe = GgmlType.F16, f32 = Nil, raw = bytes.array.toSeq)
    val narrow = weights.tensors.map(t => if t.name.endsWith(".ffn_gate_inp.weight") then half(t) else t)
    def counted(tensors: Seq[Tensor]) = MadeUpGguf.withFile(weights.metadata, tensors) { file =>
      DeviceNeeds(file, None, ModelConfig.fromGguf(file), 1, 8, _ => 0L).weights
    }
    assertEquals(counted(narrow), counted(weights.tensors))
    // A router without a fused tensor beside it is uploaded as the file stores it.
    MadeUpGguf.withFile(Nil, narrow.filter(_.name == "blk.0.ffn_gate_inp.weight")) { file =>
      val router = file.tensor("blk.0.ffn_gate_inp.weight")
      assertEquals(DeviceNeeds.inLayerOnDevice(file)(router), GgmlType.F16.byteSize(router.elems))
    }
  }

  test("Q8_0 written with a factor stays within half the stored scale and float16's rounding of it") {
    val values = scallama.Fixtures.randomVector(4096, 9)
    val back = eightBitted(values, 1.25f)
    for block <- values.indices.grouped(32); i <- block do
      val scale  = block.map(j => Math.abs(values(j) * 1.25f)).max / 127f
      val stored = java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(scale))
      assert(Math.abs(back(i) - values(i) * 1.25f) <= stored / 2 + 127 * Math.abs(stored - scale) + 1e-6f * scale, clues(i, back(i), values(i)))
  }

  test("a Q8_0 block whose scale float16 cannot hold is written as zeros") {
    for most <- Seq(1e-7f, 1e7f) do
      val values = Array.tabulate(32)(i => most * (i - 16) / 16f)
      val out = java.lang.foreign.Arena.ofAuto().allocate(GgmlType.Q8_0.byteSize(32L), 2)
      scallama.gguf.Recode.eightBit(values, 1f, out)
      assertEquals(out.toArray(ValueLayout.JAVA_BYTE).toSeq, Seq.fill(34)(0.toByte), clues(most))
  }

object Gemma4ExpertsSuite:
  private[model] def withFile(run: GgufFile => Unit): Unit =
    val weights = Fixture(Random(11))
    MadeUpGguf.withFile(weights.metadata, weights.tensors)(run)

  private def eightBitted(values: Array[Float], factor: Float): Array[Float] =
    val out = java.lang.foreign.Arena.ofAuto().allocate(GgmlType.Q8_0.byteSize(values.length.toLong), 2)
    scallama.gguf.Recode.eightBit(values, factor, out)
    Dequant.all(TensorInfo("q8", IArray(values.length), GgmlType.Q8_0, out))

  private val Dim        = 256
  private val Hidden     = 32
  private val Experts    = 4
  private val Used       = 2
  private val Vocabulary = 8
  private val FfnWidth   = 64
  private val Heads      = 2
  private val Eps        = 1e-6
  // The first layer sees a window and has values of its own; the second is global, without them.
  private val HeadWidths = Seq(32, 64)

  /** Q5_1 blocks whose values lie around zero, as a trained model's do: the fixture's offset
    * makes them all positive, so that every expert puts out much the same direction, which the
    * norm after the experts then makes the same whatever their factors.
    */
  private def centred(t: TensorInfo): TensorInfo =
    val half = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN)
    for block <- 0L until t.data.byteSize() / t.tpe.blockBytes do
      val at = block * t.tpe.blockBytes
      val step = java.lang.Float.float16ToFloat(t.data.get(half, at))
      t.data.set(half, at + 2, java.lang.Float.floatToFloat16(-15.5f * step))
    t

  /** What the reference does as llama.cpp, or in one point otherwise. */
  enum Variant:
    case AsLlamaCpp, HalvesSwapped, NoDownFactors, RouterUnscaled, ValuesAfterKeyNorm, DenseOnly, ExpertsOnly

  /** @param beforeGains what becomes of the experts' input gains (`pre_ffw_norm_2`) as drawn */
  private final class Fixture(random: Random, beforeGains: Array[Float] => Array[Float] = identity):
    private def values(n: Int, scale: Double): Array[Float] = Array.fill(n)(((random.nextDouble() - 0.5) * 2 * scale).toFloat)
    private def gains(n: Int): Array[Float] = Array.fill(n)((0.5 + random.nextDouble()).toFloat)
    private val f32 = scala.collection.mutable.LinkedHashMap.empty[String, (Seq[Int], Array[Float])]
    private def add(name: String, dims: Seq[Int], data: Array[Float]): Array[Float] =
      f32(name) = (dims, data)
      data
    private val quantized = scala.collection.mutable.LinkedHashMap.empty[String, TensorInfo]

    val embedding = add("token_embd.weight", Seq(Vocabulary, Dim), values(Vocabulary * Dim, 0.3))
    val outNorm   = add("output_norm.weight", Seq(Dim), gains(Dim))

    final class Layer(l: Int):
      private def name(part: String) = s"blk.$l.$part.weight"
      private val width = HeadWidths(l)
      val attnNorm = add(name("attn_norm"), Seq(Dim), gains(Dim))
      add(name("attn_q"), Seq(Heads * width, Dim), values(Heads * width * Dim, 0.1))
      add(name("attn_q_norm"), Seq(width), gains(width))
      val kNorm = add(name("attn_k_norm"), Seq(width), gains(width))
      val k = add(name("attn_k"), Seq(width, Dim), values(width * Dim, 0.1))
      val v = Option.when(l == 0)(add(name("attn_v"), Seq(width, Dim), values(width * Dim, 0.1)))
      val o = add(name("attn_output"), Seq(Dim, Heads * width), values(Dim * Heads * width, 0.1))
      val postAttention = add(name("post_attention_norm"), Seq(Dim), gains(Dim))
      val ffnNorm = add(name("ffn_norm"), Seq(Dim), gains(Dim))
      val gate = add(name("ffn_gate"), Seq(FfnWidth, Dim), values(FfnWidth * Dim, 0.1))
      val up   = add(name("ffn_up"), Seq(FfnWidth, Dim), values(FfnWidth * Dim, 0.1))
      val down = add(name("ffn_down"), Seq(Dim, FfnWidth), values(Dim * FfnWidth, 0.1))
      val denseAfter = add(name("post_ffw_norm_1"), Seq(Dim), gains(Dim))
      val before = add(name("pre_ffw_norm_2"), Seq(Dim), beforeGains(gains(Dim)))
      val routedAfter = add(name("post_ffw_norm_2"), Seq(Dim), gains(Dim))
      val after = add(name("post_ffw_norm"), Seq(Dim), gains(Dim))
      val router = add(name("ffn_gate_inp"), Seq(Experts, Dim), values(Experts * Dim, 0.02))
      val inputScale = add(s"blk.$l.ffn_gate_inp.scale", Seq(Dim), Array.fill(Dim)((20 + 20 * random.nextDouble()).toFloat))
      val factors = add(s"blk.$l.ffn_down_exps.scale", Seq(Experts), Array.fill(Experts)((0.25 + 1.75 * random.nextDouble()).toFloat))
      val outputScale = add(name("layer_output_scale"), Seq(1), Array((0.5 + random.nextDouble()).toFloat))
      private val gateUpTensor = ExpertFixture.quantized(name("ffn_gate_up_exps"), IArray(Experts, 2 * Hidden, Dim), GgmlType.Q4_K, 100 + l)
      private val downTensor = centred(ExpertFixture.quantized(name("ffn_down_exps"), IArray(Experts, Dim, Hidden), GgmlType.Q5_1, 200 + l))
      quantized(gateUpTensor.name) = gateUpTensor
      quantized(downTensor.name) = downTensor
      val gateUp = Dequant.all(gateUpTensor)
      val downs  = Dequant.all(downTensor)

    val layers = Seq(Layer(0), Layer(1))

    def metadata: Seq[(String, Meta)] = MadeUpGguf.decoderMetadata("gemma4", Dim, layers.size).filterNot((key, _) => key.endsWith(".feed_forward_length")) ++ Seq(
      "gemma4.feed_forward_length" -> Meta.Num(FfnWidth),
      "gemma4.attention.head_count_kv" -> Meta.Num(1),
      "gemma4.attention.key_length" -> Meta.Num(HeadWidths(1)),
      "gemma4.attention.value_length" -> Meta.Num(HeadWidths(1)),
      "gemma4.attention.key_length_swa" -> Meta.Num(HeadWidths(0)),
      "gemma4.attention.value_length_swa" -> Meta.Num(HeadWidths(0)),
      "gemma4.attention.sliding_window" -> Meta.Num(4),
      "gemma4.attention.sliding_window_pattern" -> Meta.Ints(Seq(1, 0)),
      "gemma4.attention.layer_norm_rms_epsilon" -> Meta.Real(Eps.toFloat),
      "gemma4.rope.freq_base" -> Meta.Real(1e6f),
      "gemma4.rope.freq_base_swa" -> Meta.Real(1e4f),
      "gemma4.expert_count" -> Meta.Num(Experts),
      "gemma4.expert_used_count" -> Meta.Num(Used),
      "gemma4.expert_feed_forward_length" -> Meta.Num(Hidden),
      "gemma4.final_logit_softcapping" -> Meta.Real(30f),
    )

    def tensors: Seq[Tensor] =
      f32.toSeq.map { case (name, (dims, data)) => Tensor(name, dims, f32 = data.toSeq) } ++
        quantized.values.map(t => Tensor(t.name, t.shape.toSeq, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toSeq))

    private def rms(x: Array[Double], gain: Option[Array[Float]] = None): Array[Double] =
      val scale = 1.0 / Math.sqrt(x.map(v => v * v).sum / x.length + Eps)
      Array.tabulate(x.length)(i => x(i) * scale * gain.fold(1.0)(_(i).toDouble))
    private def times(w: Array[Float], from: Int, rows: Int, x: Array[Double]): Array[Double] =
      Array.tabulate(rows)(r => x.indices.map(c => w(from + r * x.length + c) * x(c)).sum)
    private def gelu(v: Double): Double = Activation.Gelu(v.toFloat).toDouble
    private def plus(a: Array[Double], b: Array[Double]): Array[Double] = Array.tabulate(a.length)(i => a(i) + b(i))

    /** Logits after `token` at position 0, by llama.cpp's graph or with `variant` in it. */
    def reference(token: Int, variant: Variant): Array[Double] =
      val start = Array.tabulate(Dim)(i => embedding(token * Dim + i) * Math.sqrt(Dim))
      val end = layers.zipWithIndex.foldLeft(start) { case (x, (layer, l)) =>
        import layer.*
        val n = rms(x, Some(attnNorm))
        val width = HeadWidths(l)
        val keys = times(k, 0, width, n)
        // A layer without values of its own takes the keys as they are projected, before their norm.
        val raw = v.fold(if variant == Variant.ValuesAfterKeyNorm then rms(keys, Some(kNorm)) else keys)(times(_, 0, width, n))
        // With one key, every head's attention is its values; both heads share the one.
        val values = rms(raw)
        val attn = Array.tabulate(Heads * width)(i => values(i % width))
        val attnOut = plus(x, rms(times(o, 0, Dim, attn), Some(postAttention)))
        val n1 = rms(attnOut, Some(ffnNorm))
        val inner = Array.tabulate(FfnWidth)(j => gelu(times(gate, j * Dim, 1, n1)(0)) * times(up, j * Dim, 1, n1)(0))
        val dense = rms(times(down, 0, Dim, inner), Some(denseAfter))
        val n2 = rms(attnOut, Some(before))
        val routerInput = if variant == Variant.RouterUnscaled then n2 else
          val plain = rms(attnOut)
          Array.tabulate(Dim)(c => plain(c) / Math.sqrt(Dim) * inputScale(c))
        val logits = times(router, 0, Experts, routerInput)
        val chosen = logits.indices.sortBy(e => -logits(e)).take(Used)
        val shares = chosen.map(e => Math.exp(logits(e) - logits.max))
        val mix = chosen.zip(shares).foldLeft(Array.fill(Dim)(0.0)) { case (sum, (e, share)) =>
          val g = times(gateUp, e * 2 * Hidden * Dim, Hidden, n2)
          val u = times(gateUp, (e * 2 + 1) * Hidden * Dim, Hidden, n2)
          val inner = Array.tabulate(Hidden)(j => if variant == Variant.HalvesSwapped then gelu(u(j)) * g(j) else gelu(g(j)) * u(j))
          val factor = if variant == Variant.NoDownFactors then 1.0 else factors(e).toDouble
          val y = times(downs, e * Dim * Hidden, Dim, inner)
          Array.tabulate(Dim)(i => sum(i) + share / shares.sum * factor * y(i))
        }
        val routed = rms(mix, Some(routedAfter))
        val both = variant match
          case Variant.DenseOnly   => dense
          case Variant.ExpertsOnly => routed
          case _                   => plus(dense, routed)
        plus(attnOut, rms(both, Some(after))).map(_ * outputScale(0))
      }
      val last = rms(end, Some(outNorm))
      Array.tabulate(Vocabulary)(t => 30 * Math.tanh(times(embedding, t * Dim, 1, last)(0) / 30))
