package scallama.cuda

import scallama.{CardSuite, Fixtures, loop, sumOf}
import scallama.backend.{Backend, CpuBackend, DeltaShape, FlashMath, KeptAfter, Span}
import scala.concurrent.duration.Duration
import scala.util.Using

class NemoDeltaSuite extends CardSuite:
  import NemoDelta.Shape

  override val cardLimit = Duration(5, "min")

  private final case class Inputs(
      shape: Shape, history: Array[Float], state: Array[Float], p: Array[Float], conv: Array[Float],
      alpha: Array[Float], beta: Array[Float], a: Array[Float], bias: Array[Float], gate: Array[Float], gain: Array[Float],
  )

  private def random(shape: Shape, rows: Int, seed: Long, fresh: Boolean = false): Inputs =
    import Fixtures.randomVector
    import shape.{heads, keys, values}
    val width = heads * (4 * keys + 3 * values)
    val channels = heads * values
    Inputs(shape,
      if fresh then new Array[Float](3 * width) else randomVector(3 * width, seed),
      if fresh then new Array[Float](channels * keys) else randomVector(channels * keys, seed + 1, 0.1f),
      randomVector(rows * width, seed + 2), randomVector(width * 4, seed + 3, 0.4f),
      randomVector(rows * heads, seed + 4), randomVector(rows * 3 * heads, seed + 5),
      randomVector(heads, seed + 6).map(x => -math.abs(x) - 0.01f), randomVector(heads, seed + 7),
      randomVector(rows * channels, seed + 8), randomVector(channels, seed + 9, 0.4f).map(_ + 1f),
    )

  private final case class Result(history: Array[Float], state: Array[Float], out: Array[Float])

  /** Compute one token at a time in double precision. The convolution reads the original rows
    * directly, so its window never depends on where the caller split the sequence.
    */
  private final class Reference(in: Inputs):
    import in.shape.{heads, keys, values, decayMin}
    private val width = heads * (4 * keys + 3 * values)
    private val raw = in.history ++ in.p
    private val state = in.state.map(_.toDouble)

    private def sigmoid(x: Double): Double = 1.0 / (1.0 + math.exp(-x))
    private def silu(x: Double): Double = x * sigmoid(x)

    def run(first: Int, rows: Int): Result =
      val out = new Array[Float](rows * heads * values)
      for t <- first until first + rows do
        val mixed = Array.tabulate(width) { c =>
          val x = sumOf(4)(j => raw((t + j) * width + c).toDouble * in.conv(c * 4 + j))
          silu(x)
        }
        def normalized(at: Int): Array[Double] =
          val squares = sumOf(keys)(i => mixed(at + i) * mixed(at + i))
          val norm = math.sqrt(squares + 1e-6)
          Array.tabulate(keys)(i => mixed(at + i) / norm)

        for h <- 0 until heads do
          val q = normalized(h * keys)
          val lift = in.alpha(t * heads + h).toDouble + in.bias(h)
          val softplus = if lift > 20 then lift else math.log1p(math.exp(lift))
          val rawLogDecay = in.a(h) * softplus
          val logDecay = if decayMin < 0f then math.max(rawLogDecay, decayMin.toDouble) else rawLogDecay
          val decay = math.exp(logDecay)
          val base = h * values * keys
          loop(values * keys)(i => state(base + i) *= decay)
          for step <- 0 until 3 do
            val index = step * heads + h
            val k = normalized((heads + index) * keys)
            val v = 4 * heads * keys + index * values
            val beta = sigmoid(in.beta(t * 3 * heads + index))
            loop(values) { j =>
              val row = base + j * keys
              val predicted = sumOf(keys)(i => state(row + i) * k(i))
              val delta = beta * (mixed(v + j) - predicted)
              loop(keys)(i => state(row + i) += delta * k(i))
            }
          val gated = Array.tabulate(values) { j =>
            val row = base + j * keys
            val read = sumOf(keys)(i => state(row + i) * q(i)) / math.sqrt(keys)
            read * silu(in.gate((t * heads + h) * values + j))
          }
          val rms = math.sqrt(sumOf(values)(j => gated(j) * gated(j)) / values + 1e-5)
          loop(values) { j =>
            out(((t - first) * heads + h) * values + j) = (in.gain(h * values + j) * gated(j) / rms).toFloat
          }
      val end = (first + rows) * width
      Result(raw.slice(end, end + 3 * width), state.map(_.toFloat), out)

  /** Alternate between sequences on one operator, keeping each sequence's memory on the card. */
  private def checkOnCard(chunks: Seq[Int], inputs: Inputs*): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = true, FileStore.byDefault, memory)
      try
        val op = NemoDelta(kernels, memory)
        def upload(data: Array[Float]): DevPtr =
          val ptr = memory.alloc(data.length * 4L)
          driver.upload(ptr, data, data.length)
          ptr

        final class Sequence(in: Inputs, sequence: Int):
          private val ref = Reference(in)
          private val history = upload(in.history)
          private val state = upload(in.state)
          private val p = upload(in.p)
          private val conv = upload(in.conv)
          private val alpha = upload(in.alpha)
          private val beta = upload(in.beta)
          private val a = upload(in.a)
          private val bias = upload(in.bias)
          private val gate = upload(in.gate)
          private val gain = upload(in.gain)
          private val out = upload(Array.fill(in.gate.length)(Float.NaN))

          def check(first: Int, rows: Int): Unit =
            val head = first * in.shape.heads
            val at = head * in.shape.values
            op.run(in.shape, rows, history, state, p.floats(first * in.shape.width), conv,
              alpha.floats(head), beta.floats(3 * head), a, bias, gate.floats(at), gain, out.floats(at))
            val expected = ref.run(first, rows)
            def compare(name: String, ptr: DevPtr, want: Array[Float], tolerance: Float): Unit =
              val got = new Array[Float](want.length)
              driver.download(ptr, got)
              loop(want.length) { i =>
                val limit = tolerance * (1f + math.abs(want(i)))
                if !(math.abs(got(i) - want(i)) <= limit) then
                  fail(s"${in.shape} sequence $sequence from $first for $rows rows, $name[$i] got ${got(i)}, expected ${want(i)}")
              }
            compare("history", history, expected.history, 0f)
            compare("state", state, expected.state, 1e-5f)
            compare("output", out.floats(at), expected.out, 5e-5f)

        val sequences = inputs.zipWithIndex.map((in, i) => Sequence(in, i))
        for (first, rows) <- chunks.scanLeft(0)(_ + _).zip(chunks); seq <- sequences do seq.check(first, rows)
      finally
        kernels.unload()
        memory.release()
    }

  // The same short vector for q and all three keys. Its squared length after SiLU is
  // comparable to the normalization epsilon. Only the first column can change after decay.
  private def repeated: Inputs =
    val p = Array.fill(4)(Array(0.002f, 0f, 0f)).flatten ++ Array(1f, 0f, 0f, 1f, -1f, 1f)
    val taps = Array.tabulate(4 * p.length)(i => if i % 4 == 3 then 1f else 0f)
    Inputs(Shape(1, 3, 2), new Array[Float](3 * p.length), Array(2f, 4f, 6f, -2f, -4f, -6f), p, taps,
      Array(0f), Array(0f, 0f, 0f), Array(-1f), Array(0f), Array(1f, -1f), Array(2f, 3f))

  test("the scalar recurrence gives the closed form for three updates along one key") {
    val result = Reference(repeated).run(0, 1)
    val x = 0.002f.toDouble / (1 + math.exp((-0.002f).toDouble))
    val k = x / math.sqrt(x * x + 1e-6)
    val pos = 1 / (1 + math.exp(-1))
    val neg = -1 / (1 + math.exp(1))
    // Half the old state survives decay. Each update multiplies the first column
    // by r, then adds k/2 times its value, so the first addition is scaled twice.
    val r = 1 - k * k / 2
    val u = r * r * r + k / 2 * (r * r * pos + neg)
    val v = -r * r * r + k / 2 * (r * pos + pos)
    val want = Array(u, 2.0, 3.0, v, -2.0, -3.0)
    for i <- want.indices do assertEqualsFloat(result.state(i), want(i).toFloat, 1e-7f)
    val left = u * k * pos / math.sqrt(3)
    val right = v * k * neg / math.sqrt(3)
    val rms = math.sqrt((left * left + right * right) / 2 + 1e-5)
    assertEqualsFloat(result.out(0), (2 * left / rms).toFloat, 1e-6f)
    assertEqualsFloat(result.out(1), (3 * right / rms).toFloat, 1e-6f)
  }

  test("dimensions accept Flash's log-decay floor and reject positive or non-finite bounds") {
    val shape = DeltaShape(40, 40, 128, 4, updates = 3, valueWidth = Some(64), decayMin = -20f)
    val dims = NemoDelta.dimensions(shape, 1e-5f)
    assertEquals(dims, Shape(40, 128, 64, -20f))
    for bad <- Seq(1f, Float.NaN, Float.NegativeInfinity) do
      intercept[IllegalArgumentException](Shape(40, 128, 64, bad))
  }

  test("Flash's log-decay floor matches the processor where it clips and where it does not") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import FlashMath.{decay as d, floats}
    val heads = d("heads").num.toInt
    val keys = d("key_dim").num.toInt
    val values = d("value_dim").num.toInt
    val rows = d("rows").num.toInt
    val decayMin = d("decay_min").num.toFloat
    val in = Inputs(Shape(heads, keys, values, decayMin), floats(d("history")), floats(d("state0")),
      floats(d("mixed")), floats(d("conv")), floats(d("alpha")), floats(d("beta")),
      floats(d("ssm_a")), floats(d("dt_bias")), floats(d("gate")), floats(d("gain")))
    // Check both the operator directly and through CudaBackend.deltaNet against CpuBackend.
    checkOnCard(Seq(1, 2, 1), in)
    Using.resources(CudaBackend(exact = true), CpuBackend()) { (card, cpu) =>
      val shape = DeltaShape(heads, heads, keys, 4, updates = 3, valueWidth = Some(values), decayMin = decayMin)
      def weights(b: Backend): b.DeltaWeights =
        def tensor(name: String, data: Array[Float], columns: Int) = b.weight(Fixtures.f32Tensor(name, data.length / columns, columns, data))
        b.DeltaWeights(tensor("conv", in.conv, 4), tensor("bias", in.bias, heads), tensor("a", in.a, heads), tensor("gain", in.gain, shape.valueDim))

      val cardState = card.memory(1, shape.memory)
      card.setup.driver.upload(cardState.inputs, in.history, in.history.length)
      card.setup.driver.upload(cardState.maps, in.state, in.state.length)
      val out = card.alloc(in.gate.length)
      card.deltaNet(Fixtures.upload(card, in.p), Fixtures.upload(card, in.gate), Fixtures.upload(card, in.beta),
        Fixtures.upload(card, in.alpha), Seq(card.Continued(cardState, Span(0, rows, 0))), 0, weights(card), shape, 1e-5f, out)

      val cpuState = cpu.memory(1, shape.memory)
      Array.copy(in.history, 0, cpuState.inputs(0), 0, in.history.length)
      Array.copy(in.state, 0, cpuState.maps(0), 0, in.state.length)
      val expected = new Array[Float](in.gate.length)
      cpu.deltaNet(in.p, in.gate, in.beta, in.alpha, Seq(cpu.Continued(cpuState, Span(0, rows, 0))), 0, weights(cpu), shape, 1e-5f, expected)

      val actual = new Array[Float](expected.length)
      card.read(out, 0, actual)
      assert(Fixtures.relativeError(actual, expected) < 5e-5, clues(Fixtures.relativeError(actual, expected)))
      val matrix = new Array[Float](in.state.length)
      card.setup.driver.download(cardState.maps, matrix)
      assert(Fixtures.relativeError(matrix, cpuState.maps(0)) < 1e-5, clues(Fixtures.relativeError(matrix, cpuState.maps(0))))
    }
  }

  test("decode decays once, reads after all three updates and gates before RMS") {
    val in = random(Shape(3, 35, 17), 1, 10)
    val extreme = in.copy(alpha = Array(800f, -800f, 0f), a = Array(-0.001f, -1f, -1f))
    checkOnCard(Seq(1), repeated, extreme, in.copy(p = in.p.map(_ => 0f), history = in.history.map(_ => 0f)))
  }

  test("a finite query, key or gated value whose square exceeds Float still normalizes") {
    val taps = Array.tabulate(28)(i => if i % 4 == 3 then 1f else 0f)
    val one = Inputs(Shape(1, 1, 1), new Array[Float](21), Array(0f), Array.fill(7)(1f), taps,
      Array(0f), Array(0f, 0f, 0f), Array(-1f), Array(0f), Array(1f), Array(1f))
    checkOnCard(Seq(1), one.copy(p = one.p.updated(0, 1e20f)), one.copy(p = one.p.updated(3, 1e20f)),
      one.copy(gate = Array(1e20f)))
  }

  test("the final read keeps a small component between cancelling state entries") {
    // Lane zero reads the only three nonzero products in this order.
    val shape = Shape(1, 65, 1)
    val p = new Array[Float](shape.width)
    for i <- Seq(0, 32, 64) do p(i) = 1f
    val taps = Array.tabulate(4 * shape.width)(i => if i % 4 == 3 then 1f else 0f)
    val state = new Array[Float](65)
    state(0) = 65536f
    state(32) = 0.002f
    state(64) = -65536f
    val in = Inputs(shape, new Array[Float](3 * shape.width), state, p, taps,
      Array(0f), Array(0f, 0f, 0f), Array(-1f), Array(0f), Array(1f), Array(1f))
    checkOnCard(Seq(1), in)
  }

  test("odd heads and widths keep independent histories and states across prompt and decode calls") {
    val chunks = Seq(1, 2, 3, 15, 16, 17, 63, 64, 65, 257, 1)
    val shape = Shape(3, 35, 17)
    checkOnCard(chunks, random(shape, chunks.sum, 21), random(shape, chunks.sum, 45, fresh = true))
  }

  test("all 24 heads with 64 by 128 matrices agree through prefill and the next token") {
    val chunks = Seq(1, 65, 1)
    checkOnCard(chunks, random(Shape(24, 128, 64), chunks.sum, 86))
  }

  test("a pass keeps both parts of a layer's state at two marks within a second sequence") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CudaBackend(exact = true), CpuBackend()) { (card, cpu) =>
      val shape = DeltaShape(2, 2, 128, 4, updates = 3, valueWidth = Some(64))
      val in = random(Shape(2, 128, 64), 12, 27, fresh = true)
      def weights(b: Backend): b.DeltaWeights =
        def tensor(name: String, data: Array[Float], columns: Int) = b.weight(Fixtures.f32Tensor(name, data.length / columns, columns, data))
        b.DeltaWeights(tensor("conv", in.conv, 4), tensor("bias", in.bias, 2), tensor("a", in.a, 2), tensor("gain", in.gain, shape.valueDim))

      val first = Span(0, 2, 0)
      val second = Span(2, 7, 0)
      val last = Span(9, 3, 2)
      val live = card.memory(2, shape.memory)
      val other = card.memory(2, shape.memory)
      val marks = Vector(3, 7).map(n => KeptAfter(n, card.memory(2, shape.memory)))
      val runs = Seq(card.Continued(other, first), card.Continued(card.keepingAfter(live, marks), second), card.Continued(other, last))
      val output = card.alloc(in.gate.length)
      card.deltaNet(Fixtures.upload(card, in.p), Fixtures.upload(card, in.gate),
        Fixtures.upload(card, in.beta), Fixtures.upload(card, in.alpha), runs, 1, weights(card), shape, 1e-5f, output)

      val gain = weights(cpu)
      val expected = new Array[Float](in.gate.length)
      val left = cpu.memory(2, shape.memory)
      val right = cpu.memory(2, shape.memory)
      def advance(state: cpu.Memory, span: Span): Unit =
        cpu.deltaNet(in.p, in.gate, in.beta, in.alpha, Seq(cpu.Continued(state, span)), 1, gain, shape, 1e-5f, expected)
      def compare(device: card.Memory, reference: cpu.Memory): Unit =
        val history = new Array[Float](shape.memory.window)
        val matrix = new Array[Float](shape.memory.matrices)
        card.setup.driver.download(device.inputs + device.inputBytes, history)
        card.setup.driver.download(device.maps + device.mapBytes, matrix)
        assert(history.sameElements(reference.inputs(1)))
        assert(Fixtures.relativeError(matrix, reference.maps(1)) < 1e-5)

      advance(left, first)
      advance(right, Span(2, 3, 0))
      compare(marks.head.state, right)
      advance(right, Span(5, 4, 3))
      compare(marks.last.state, right)
      compare(live, right)
      advance(left, last)
      compare(other, left)
      val actual = new Array[Float](expected.length)
      card.read(output, 0, actual)
      assert(Fixtures.relativeError(actual, expected) < 5e-5)
    }
  }
