package scallama.backend

import scallama.backend.CpuBackend.Matrix

class MambaSuite extends munit.FunSuite:
  private val cpu = CpuBackend()
  override def afterAll(): Unit = cpu.close()
  private def vector(xs: Float*): Matrix = Matrix(xs.toArray, 1, xs.size)
  private def silu(x: Double): Double = x / (1 + Math.exp(-x))

  test("Lightning keeps one matrix row per channel and three complete raw xBC rows") {
    val shape = MambaShape(4096, 64, 128, 8, 4)
    assertEquals(shape.projected, 10304)
    assertEquals(shape.memory, MemorySize(524288, 18432))
    assertEquals(shape.memory.devicePlanes(23).sum, 49930240L)
    intercept[IllegalArgumentException](shape.copy(heads = 48))
    intercept[IllegalArgumentException](shape.copy(groups = 3))
    intercept[IllegalArgumentException](shape.copy(state = 129))
    intercept[IllegalArgumentException](shape.copy(kernel = 3))
    intercept[IllegalArgumentException](shape.copy(inner = 1 << 30))
  }

  test("an impulse visits the taps in reverse order and leaves the raw window after three steps") {
    val shape = MambaShape(1, 1, 1, 1, 4)
    val live = cpu.memory(1, shape.memory)
    val taps = Matrix(Array(4f, 3f, 2f, 1f) ++ new Array[Float](8), 3, 4)
    val w = MambaWeights(taps, vector(0f, 1f, 0f), vector(0f), vector(0f), vector(0f), vector(1f))
    // B comes from its convolution bias alone. A = 0 keeps all prior additions.
    val out = cpu.alloc(1)
    for t <- 0 until 5 do
      val row = Array(2f, if t == 0 then 1f else 0f, 0f, 0f, 0f)
      cpu.mamba(row, Seq(cpu.Continued(live, Span(0, 1, t))), 0, w, shape, 1e-5f, out)
      val window = Seq.tabulate(9)(i => if i == (2 - t) * 3 then 1f else 0f)
      assertEquals(live.inputs(0).toSeq, window)
      val expected = (1 to (t + 1).min(4)).map(i => silu(i)).sum * silu(1) * Math.log(2)
      assertEqualsDouble(live.maps(0)(0).toDouble, expected, 1e-6)
      assertEquals(out(0), 0f)
  }

  test("heads 7 and 8 use different B and C, decay before adding, then gate before group RMS") {
    val shape = MambaShape(16, 16, 2, 2, 4)
    val live = cpu.memory(2, shape.memory)
    val taps = Matrix(Array.tabulate(96)(i => if i % 4 == 3 then 1f else 0f), 24, 4)
    val gate = Array.tabulate(16)(i => if i % 2 == 0 then -1f else 2f)
    val x = Array.tabulate(16)(i => i / 16f)
    val raw = x ++ Array(1f, 0f, 0f, 2f, 3f, 0f, 0f, 4f)
    val row = gate ++ raw ++ Array.fill(16)(-1f)
    val gain = Matrix(Array.tabulate(16)(i => (i + 1) / 8f), 2, 8)
    def heads(f: Int => Float) = Matrix(Array.tabulate(16)(f), 16, 1)
    val w = MambaWeights(taps, vector((Array.fill(16)(1f) ++ new Array[Float](8))*),
      vector(Array.fill(16)(1f)*), heads(i => if i < 8 then -1f else -2f), heads(i => i / 16f), gain)
    java.util.Arrays.fill(live.maps(1), 2f)
    val out = cpu.alloc(16)
    cpu.mamba(row, Seq(cpu.Continued(live, Span(0, 1, 0))), 1, w, shape, 1e-5f, out)
    assert(live.maps(0).forall(_ == 0f) && live.inputs(0).forall(_ == 0f))
    assert(live.inputs(1).takeRight(24).sameElements(raw))
    // Time logit plus bias is zero, so decay is 1/2 or 1/4. B and C have
    // only their first or second coordinate nonzero, respectively.
    val gated = Array.tabulate(16) { h =>
      val input = silu(x(h) + 1.0)
      val kept = if h < 8 then 1.0 else 0.5
      val update = kept + input * Math.log(2) * silu(if h < 8 then 1 else 2)
      val index = if h < 8 then 0 else 1
      assertEqualsDouble(live.maps(1)(2 * h + index).toDouble, update, 1e-6)
      assertEqualsDouble(live.maps(1)(2 * h + 1 - index).toDouble, kept, 1e-6)
      (update * silu(if h < 8 then 3 else 4) + input * h / 16) * silu(gate(h))
    }
    for group <- gated.indices.grouped(8) do
      val rms = Math.sqrt(group.map(i => gated(i) * gated(i)).sum / 8 + 1e-5)
      for i <- group do assertEqualsDouble(out(i).toDouble, gated(i) / rms * gain.data(i), 1e-6)
  }

  test("time steps can vanish or exceed the initialization bounds") {
    val shape = MambaShape(2, 2, 1, 1, 4)
    val live = cpu.memory(1, shape.memory)
    java.util.Arrays.fill(live.maps(0), 1f)
    val w = MambaWeights(Matrix(new Array[Float](16), 4, 4), vector(1f, 1f, 1f, 1f),
      vector(0f, 0f), vector(-1f, -1f), vector(0f, 0f), vector(1f, 1f))
    val row = Array(1f, 1f, 0f, 0f, 0f, 0f, -1000f, 1000f)
    cpu.mamba(row, Seq(cpu.Continued(live, Span(0, 1, 0))), 0, w, shape, 1e-5f, cpu.alloc(2))
    assertEquals(live.maps(0)(0), 1f)
    assertEquals(live.maps(0)(1), (silu(1).toFloat * 1000f) * silu(1).toFloat)
  }
