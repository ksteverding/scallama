package scallama.backend

import java.lang.foreign.MemorySegment
import scala.util.Using
import scallama.backend.CpuBackend.Matrix
import scallama.gguf.{GgmlType, TensorInfo}

class NemoOpsSuite extends munit.FunSuite:
  private val processor = CpuBackend()
  override def afterAll(): Unit = processor.close()
  private val log3 = Math.log(3.0).toFloat
  private val routing = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 3.16f)
  private def vector(xs: Float*): Matrix = Matrix(xs.toArray, 1, xs.size)

  test("one decay and three corrections of each rectangular matrix, then SiLU gates before RMS"):
    Using.resource(CpuBackend()) { cpu =>
      val shape = DeltaShape(2, 2, 4, kernel = 3, updates = 3, valueWidth = Some(2), decayMin = -Math.log(4.0).toFloat)
      val state = cpu.memory(1, shape.memory)
      java.util.Arrays.fill(state.maps(0), 8f)
      // The two heads correct only the first and last coordinates respectively. The previous
      // row supplies the first value. At 32 and 64 SiLU rounds to its argument in a float.
      val keys = Array(32f, 0f, 0f, 0f, 0f, 0f, 0f, 32f)
      val values = Array(0f, 64f, 0f, 32f, 64f, 32f, 64f, 0f, 32f, 0f, 32f, 64f)
      val mixed = keys.updated(0, 0.002f) ++ keys ++ keys ++ keys ++ values
      val previous = new Array[Float](shape.mixedDim)
      previous(4 * keys.length) = 32f
      Array.copy(previous, 0, state.inputs(0), shape.mixedDim, shape.mixedDim)
      val taps = Matrix(Array.fill(shape.mixedDim)(Array(0f, 1f, 1f)).flatten, shape.mixedDim, 3)
      val gain = vector(1f, 2f, 3f, 4f)
      val weights = cpu.DeltaWeights(taps, vector(1f, -1f), vector(-1f, -3f), gain)
      val gate = Array(0.001f, -0.002f, 1f, -0.5f)
      val beta = Array(0f, -log3, log3, 0f, -log3, log3)
      val out = cpu.alloc(4)
      cpu.deltaNet(mixed, gate, beta, Array(-1f, 1f), Seq(cpu.Continued(state, Span(0, 1, 1))), 0, weights, shape, 1e-5f, out)
      assertEquals(state.inputs(0).toSeq, (previous ++ mixed).toSeq)
      // Decay by 1/2 and 1/4 (clipped from 1/8). The corrected pairs go through
      // (18,34), (52.5,32.5) and (1.5,9.5), (32.75,4.75) before the last correction.
      assertEquals(state.maps(0).toSeq, Seq(47.375f, 4f, 4f, 4f, 24.375f, 4f, 4f, 4f,
        2f, 2f, 2f, 32.1875f, 2f, 2f, 2f, 49.1875f))
      def silu(x: Double): Double = x / (1 + Math.exp(-x))
      val q = silu(0.002)
      val short = q / Math.sqrt(q * q + 1e-6)
      val read = Seq(47.375 * short, 24.375 * short, 32.1875, 49.1875)
      val gated = read.indices.map(i => read(i) * silu(gate(i)) / 2)
      for pair <- read.indices.grouped(2) do
        val rms = Math.sqrt(pair.map(i => gated(i) * gated(i)).sum / 2 + 1e-5)
        for i <- pair do assertEqualsDouble(out(i).toDouble, gated(i) * gain.data(i) / rms, 1e-6)
    }

  test("the signed indexer keeps every position through 2048 and the earlier tie at the cutoff"):
    val nemo = processor.nemoOps.get
    val choice = BlockChoice(heads = 2, dim = 2, most = 2048, block = 1)
    val cache = new Array[Float](2049 * 2)
    val index = DeltaMemory(IArray.empty, IArray(cache))
    val queries = Array(1f, 0f, 0f, 1f)
    val weights = Array(1f, -2f)
    // Before the common scale, position 0 scores zero and positions 1 and 2047 tie at -2.
    cache(0) = -8f
    cache(2) = 2f
    cache(3) = 2f
    val chosen = Array.fill(4096)(-1f)
    nemo.choose(Array(-4f, 1f, 1f, 0f), queries ++ queries, weights ++ weights, index, Span(0, 2, 2047), 0, choice, chosen)
    val prefix: Seq[Float] = (0 until 2048).map(_.toFloat)
    assertEquals(chosen.take(2048).toSeq, prefix)
    assertEquals(chosen.drop(2048).toSeq, prefix.init :+ 2048f)
    assertEquals(cache.takeRight(4).toList, List(-4f, 1f, 1f, 0f))
    // A replacement current key ties too, so now position 2047 wins a place.
    java.util.Arrays.fill(chosen, -1f)
    nemo.choose(Array(0f, 1f), queries, weights, index, Span(0, 1, 2048), 0, choice, chosen)
    assertEquals(chosen.take(2048).toSeq, prefix)

  test("selection adds bias to sigmoid probabilities and shares use only the selected probabilities"):
    val routes = Routing.select(Array(log3, 0f, -log3), 1, 3, 2, routing, Some(IArray(-0.5f, 0f, 0.375f)))
    assertEquals(routes.experts.toList, List(2, 1))
    assertEqualsDouble(routes.weights(0).toDouble, 3.16 / 3, 1e-6)
    assertEqualsDouble(routes.weights(1).toDouble, 3.16 * 2 / 3, 1e-6)

  test("two MXFP4 experts square the soft-capped ReLU and bound the routing denominator below"):
    // The first packed byte of each listed row sets columns 0 and 16 at unit scale.
    def tensor(name: String, rows: Int, cols: Int, entries: (Int, Int, Int)*): TensorInfo =
      val data = new Array[Byte](2 * rows * cols / 32 * 17)
      for (expert, row, packed) <- entries do
        val at = (expert * rows + row) * (cols / 32) * 17
        data(at) = 127
        data(at + 1) = packed.toByte
      TensorInfo(name, IArray(2, rows, cols), GgmlType.MXFP4, MemorySegment.ofArray(data))
    // At output 3 the two experts give 2φ(x) + φ(-x) and -φ(2x).
    val up = tensor("up", 64, 32, (0, 0, 2), (0, 16, 10), (1, 0, 4))
    val down = tensor("down", 32, 64, (0, 3, 0x24), (1, 3, 0x0a))
    val x = new Array[Float](64)
    x(0) = 16f
    x(32) = -16f
    val tiny = -Math.log(65535.0).toFloat
    val out = Array.fill(64)(Float.NaN)
    processor.nemoOps.get.experts(x, Array(log3, -log3, tiny, tiny), 2, up, down, vector(0f, 1f), 2, routing, out, NemoOps.leastSum(routing.biasSpace))
    def positive(a: Double): Double = Math.pow(16 * Math.tanh(a / 16), 2)
    assertEqualsDouble(out(3).toDouble, 3.16 * (1.5 * positive(16) - 0.25 * positive(32)), 1e-4)
    // Each probability is 2^-16, so dividing by 2^-14 gives each expert a quarter.
    assertEqualsDouble(out(35).toDouble, 3.16 * positive(16) / 4, 1e-4)
    assert(out.indices.filterNot(i => i == 3 || i == 35).forall(i => out(i) == 0f))

  test("a small term in an index score can decide the last selected token"):
    val keys = Array.tabulate(4)(t => Array(1073741824f, t.toFloat)).flatten
    val memory = DeltaMemory(IArray.empty, IArray(keys))
    val chosen = new Array[Float](3)
    processor.nemoOps.get.choose(keys.takeRight(2), Array(1f, 1f), Array(1f), memory, Span(0, 1, 3), 0,
      BlockChoice(heads = 1, dim = 2, most = 3, block = 1), chosen)
    assertEquals(chosen.toList, List(1f, 2f, 3f))

  test("the log-decay floor matches the independent double-precision reference and rejects invalid bounds"):
    for bad <- Seq(1f, Float.NaN, Float.NegativeInfinity, Float.PositiveInfinity) do
      intercept[IllegalArgumentException](DeltaShape(1, 1, 4, 4, decayMin = bad))
    import FlashMath.{decay as d, floats}
    val heads = d("heads").num.toInt
    val keyDim = d("key_dim").num.toInt
    val valueDim = d("value_dim").num.toInt
    val kernel = d("kernel").num.toInt
    val updates = d("updates").num.toInt
    val rows = d("rows").num.toInt
    val eps = d("eps").num.toFloat
    val history = floats(d("history"))
    val state0 = floats(d("state0"))
    val mixed = floats(d("mixed"))
    val conv = floats(d("conv"))
    val alpha = floats(d("alpha"))
    val beta = floats(d("beta"))
    val ssmA = floats(d("ssm_a"))
    val dtBias = floats(d("dt_bias"))
    val gate = floats(d("gate"))
    val gain = floats(d("gain"))

    for (label, decayMin) <- Seq("unbounded" -> 0f, "bounded" -> d("decay_min").num.toFloat) do
      val shape = DeltaShape(heads, heads, keyDim, kernel, updates = updates, valueWidth = Some(valueDim), decayMin = decayMin)
      val state = processor.memory(1, shape.memory)
      Array.copy(history, 0, state.inputs(0), 0, history.length)
      Array.copy(state0, 0, state.maps(0), 0, state0.length)
      val weights = processor.DeltaWeights(
        Matrix(conv, shape.mixedDim, kernel),
        Matrix(dtBias, 1, heads),
        Matrix(ssmA, 1, heads),
        Matrix(gain, 1, heads * valueDim),
      )
      val out = processor.alloc(rows * heads * valueDim)
      processor.deltaNet(mixed, gate, beta, alpha, Seq(processor.Continued(state, Span(0, rows, 0))), 0, weights, shape, eps, out)
      val expectedOut = floats(d(label)("out"))
      val expectedState = floats(d(label)("state"))
      for i <- expectedOut.indices do
        assertEqualsDouble(out(i).toDouble, expectedOut(i).toDouble, 1e-5 * (1.0 + Math.abs(expectedOut(i).toDouble)), clues(label, i))
      for i <- expectedState.indices do
        assertEqualsDouble(state.maps(0)(i).toDouble, expectedState(i).toDouble, 1e-5 * (1.0 + Math.abs(expectedState(i).toDouble)), clues(label, i))
    val unclipped = floats(d("unbounded")("out"))
    val clipped = floats(d("bounded")("out"))
    assert(unclipped.indices.map(i => Math.abs(unclipped(i) - clipped(i))).max > 1e-2f)

  test("logit-space and score-space router bias match the independent double-precision reference"):
    for routed <- FlashMath.routing do
      val got = RouterBiasSpace.values.map(space => space -> routed.selected(space)).toMap
      assert(!got(RouterBiasSpace.Score).experts.sameElements(got(RouterBiasSpace.Logit).experts), clues(routed.name))
      for (space, expected) <- routed.expected do
        assertEquals(got(space).experts.toSeq, expected.experts.toSeq, clues(routed.name, space))
        for i <- expected.weights.indices do
          assertEqualsDouble(got(space).weights(i).toDouble, expected.weights(i).toDouble, 1e-6, clues(routed.name, space, i))

  test("Flash divides the shares of the chosen experts by their sum however small it is, as its publisher does, and Nano has a floor"):
    val tiny = -Math.log(65535.0).toFloat
    def shares(space: RouterBiasSpace) =
      val policy = routing.copy(biasSpace = space)
      Routing.select(Array(tiny, tiny, tiny - 4f), 1, 3, 2, policy, Some(IArray(0f, 0f, 5f)), NemoOps.leastSum(space))
    val chosen = 1 / (1 + Math.exp(4.0 - tiny))
    val (flash, nano) = (shares(RouterBiasSpace.Logit), shares(RouterBiasSpace.Score))
    assertEquals((flash.experts.toList, nano.experts.toList), (List(2, 0), List(2, 0)))
    assertEqualsDouble(flash.weights(0).toDouble, 3.16 * chosen / (chosen + 1.0 / 65536), 1e-5)
    assertEqualsDouble(flash.weights(1).toDouble, 3.16 / 65536 / (chosen + 1.0 / 65536), 1e-5)
    // 2^-16 over the floor of 2^-14.
    assertEqualsDouble(nano.weights(1).toDouble, 3.16 / 4, 1e-5)
    def alike(logit: Float) =
      Routing.select(Array(logit, logit), 1, 2, 2, routing.copy(biasSpace = RouterBiasSpace.Logit), Some(IArray(0f, 0f))).weights.toList
    for logit <- Seq(-50f, -110f, -700f) do alike(logit).foreach(share => assertEqualsDouble(share.toDouble, 1.58, 1e-5, clues(logit)))
    // Zero over zero would be no number.
    assertEquals(alike(-1000f), List(0f, 0f))
    intercept[IllegalArgumentException](
      Routing.select(Array(1f, 2f), 1, 2, 1, ExpertRouting(ExpertGating.Softmax, biasSpace = RouterBiasSpace.Logit)))
