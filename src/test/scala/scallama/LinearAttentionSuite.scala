package scallama

import scallama.backend.{Backend, CpuBackend, DeltaShape, MemorySize, Span}
import scallama.model.ModelStore
import scallama.sampling.SamplingParams
import scallama.tokenizer.{Message, Role}
import Fixtures.*
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.Using

/** Layers that keep a memory of fixed size of a sequence: linear attention by the gated delta
  * rule (Qwen3.5) and the short convolution of LFM, and the gates on what attention returns.
  * The CPU backend is the reference; the device has to agree with it, and both with themselves
  * when a sequence comes in pieces or together with others.
  */
class LinearAttentionSuite extends CardSuite:
  override val cardLimit = Duration(5, "min")

  private val cpu       = CpuBackend()
  private lazy val cuda = Option.when(hasCuda)(scallama.cuda.CudaBackend())
  override def afterAll(): Unit = cuda.foreach(_.close())

  private def gpu = { assume(cuda.isDefined, "no CUDA device"); cuda.get }

  /** A layer's inputs for `rows` rows, the same on every backend. */
  private final case class Inputs(shape: DeltaShape, rows: Int, seed: Long):
    import shape.*
    val mixed: Array[Float] = randomVector(rows * mixedDim, seed)
    val gate: Array[Float]  = randomVector(rows * valueDim, seed + 1)
    val beta: Array[Float]  = randomVector(rows * valueHeads, seed + 2)
    val alpha: Array[Float] = randomVector(rows * valueHeads, seed + 3)
    val taps        = f32Tensor("taps", mixedDim, kernel, randomVector(mixedDim * kernel, seed + 4, 0.5f))
    val decayBias   = f32Tensor("dt", 1, valueHeads, randomVector(valueHeads, seed + 5))
    // Decays are factors below one: the stored factor is negative.
    val decayFactor = f32Tensor("a", 1, valueHeads, randomVector(valueHeads, seed + 6).map(v => -Math.abs(v) - 0.01f))
    val gain        = f32Tensor("gain", 1, headDim, randomVector(headDim, seed + 7).map(_ + 1f))

  /** The layer's output for the rows of `in`, taken as the given stretches: each inner sequence
    * is one pass, in which every stretch `(sequence, row0, n)` continues its sequence. Layer
    * `slot` of `layers` is the one computed.
    */
  private def outputs(b: Backend, in: Inputs, passes: Seq[Seq[(Int, Int, Int)]], layers: Int = 2, slot: Int = 1): Array[Float] =
    import in.*, in.shape.*
    val bufs = Seq(mixed, gate, beta, alpha).map { values =>
      val buf = b.alloc(values.length)
      b.write(buf, values, values.length)
      buf
    }
    val out      = b.alloc(rows * valueDim)
    val weights  = b.DeltaWeights(b.weight(taps), b.weight(decayBias), b.weight(decayFactor), b.weight(gain))
    val memories = passes.flatten.map(_(0)).distinct.map(_ -> b.memory(layers, shape.memory)).toMap
    for pass <- passes do
      val runs = pass.map((sequence, row0, n) => b.Continued(memories(sequence), Span(row0, n, 0)))
      b.deltaNet(bufs(0), bufs(1), bufs(2), bufs(3), runs, slot, weights, shape, 1e-6f, out)
    // Some comparisons evaluate only the leading rows of a larger input.
    val end = passes.flatten.map((_, row0, n) => row0 + n).max
    val read = new Array[Float](end * valueDim)
    b.read(out, 0, read)
    read

  private val flashNext = DeltaShape(16, 48, 128, 4, sigmoidGate = true)

  test("Flash Next uses the same query for value heads 0, 16 and 32, with a nonzero sigmoid gate at zero") {
    val in = Inputs(flashNext, 1, 47)
    import flashNext.*
    // Only query zero is parallel to its key. All keys and values have just their first component.
    java.util.Arrays.fill(in.mixed, 0f)
    java.util.Arrays.fill(in.gate, 0f)
    for h <- 0 until keyHeads do
      in.mixed(h * headDim + (if h == 0 then 0 else 1)) = 1f
      in.mixed(keyDim + h * headDim) = 1f
    for h <- 0 until valueHeads do in.mixed(2 * keyDim + h * headDim) = 1f
    val out = outputs(cpu, in, Seq(Seq((0, 0, 1))))
    assertEquals(out.indices.filter(i => out(i) != 0f).toList, List(0, 16 * 128, 32 * 128))
  }

  private val shapes = Seq(flashNext, DeltaShape(16, 16, 128, 4), DeltaShape(4, 8, 64, 4), DeltaShape(2, 6, 32, 3), DeltaShape(2, 4, 80, 4), DeltaShape(2, 4, 96, 4), DeltaShape(2, 2, 256, 2))

  for shape <- shapes do
    test(s"the delta rule on the device agrees with the reference: $shape") {
      for rows <- Seq(1, 2, 37) do
        val in       = Inputs(shape, rows, 100 + rows)
        val whole    = Seq(Seq((0, 0, rows)))
        val expected = outputs(cpu, in, whole)
        assert(expected.exists(_ != 0f) && expected.forall(_.isFinite))
        val err = relativeError(outputs(gpu, in, whole), expected)
        assert(err < 2e-4, s"$rows rows: relative error $err")
    }

  test("the delta rule handles large finite inputs, extreme decay lifts, zero vectors, and empty passes") {
    val shape = DeltaShape(2, 2, 64, 2)
    import shape.*
    val rows = 3

    def runWith(b: Backend, mixed: Array[Float], gate: Array[Float], beta: Array[Float], alpha: Array[Float],
                taps: Array[Float], bias: Array[Float], factor: Array[Float], gain: Array[Float]): Array[Float] =
      val bufs = Seq(mixed, gate, beta, alpha).map { vs => val buf = b.alloc(vs.length); b.write(buf, vs, vs.length); buf }
      val out  = b.alloc(rows * valueDim)
      val w    = b.DeltaWeights(
        b.weight(f32Tensor("taps", mixedDim, kernel, taps)),
        b.weight(f32Tensor("dt", 1, valueHeads, bias)),
        b.weight(f32Tensor("a", 1, valueHeads, factor)),
        b.weight(f32Tensor("gain", 1, headDim, gain)),
      )
      val mem = b.memory(1, shape.memory)
      b.deltaNet(bufs(0), bufs(1), bufs(2), bufs(3), Seq(b.Continued(mem, Span(0, rows, 0))), 0, w, shape, 1e-6f, out)
      val read = new Array[Float](rows * valueDim)
      b.read(out, 0, read)
      read

    // Current-row pass-through taps: [0, 1] per channel.
    val passTaps = Array.tabulate(mixedDim * kernel)(i => if i % kernel == kernel - 1 then 1f else 0f)
    val onesGain = Array.fill(headDim)(1f)
    val unitGate = Array.fill(rows * valueDim)(1f)
    val zeroBeta = Array.fill(rows * valueHeads)(0f)

    // 1. Large finite Q/K (|x| = 1e20) must L2-normalize to nonzero unit vectors instead of overflowing to 0.
    val bigQK = Array.tabulate(rows * mixedDim) { i =>
      val c = i % mixedDim
      if c < 2 * keyDim then (if c % 2 == 0 then 1e20f else 2e20f) else 0.5f
    }
    val bigQKRef = runWith(cpu, bigQK, unitGate, zeroBeta, Array.fill(rows * valueHeads)(0f), passTaps, Array.fill(valueHeads)(0f), Array.fill(valueHeads)(-0.5f), onesGain)
    val bigQKGpu = runWith(gpu, bigQK, unitGate, zeroBeta, Array.fill(rows * valueHeads)(0f), passTaps, Array.fill(valueHeads)(0f), Array.fill(valueHeads)(-0.5f), onesGain)
    assert(bigQKRef.exists(math.abs(_) > 0.1f) && bigQKGpu.forall(_.isFinite), clues(bigQKRef.take(4).toSeq, bigQKGpu.take(4).toSeq))
    assert(relativeError(bigQKGpu, bigQKRef) < 1e-4, clues(bigQKRef.take(4).toSeq, bigQKGpu.take(4).toSeq))

    // 2. Large finite V (|v| = 1e20) produces large finite readouts that delta_finish must RMS-normalize without overflowing to 0.
    val bigV = Array.tabulate(rows * mixedDim) { i =>
      val c = i % mixedDim
      if c < 2 * keyDim then 1f else (if c % 2 == 0 then 1e20f else 2e20f)
    }
    val bigVRef = runWith(cpu, bigV, unitGate, zeroBeta, Array.fill(rows * valueHeads)(0f), passTaps, Array.fill(valueHeads)(0f), Array.fill(valueHeads)(-0.5f), onesGain)
    val bigVGpu = runWith(gpu, bigV, unitGate, zeroBeta, Array.fill(rows * valueHeads)(0f), passTaps, Array.fill(valueHeads)(0f), Array.fill(valueHeads)(-0.5f), onesGain)
    assert(bigVRef.exists(math.abs(_) > 0.1f) && bigVGpu.forall(_.isFinite), clues(bigVRef.take(4).toSeq, bigVGpu.take(4).toSeq))
    assert(relativeError(bigVGpu, bigVRef) < 1e-4, clues(bigVRef.take(4).toSeq, bigVGpu.take(4).toSeq))

    // 3. Extreme positive lift (800 > FP64 exp overflow 709.78) with small negative or zero decay factor must stay finite and match GPU.
    val normalIn = randomVector(rows * mixedDim, 77)
    val bigAlpha = Array.fill(rows * valueHeads)(800f)
    val extRef   = runWith(cpu, normalIn, unitGate, zeroBeta, bigAlpha, passTaps, Array.fill(valueHeads)(0f), Array(-1e-3f, 0f), onesGain)
    val extGpu   = runWith(gpu, normalIn, unitGate, zeroBeta, bigAlpha, passTaps, Array.fill(valueHeads)(0f), Array(-1e-3f, 0f), onesGain)
    assert(extRef.forall(_.isFinite) && extGpu.forall(_.isFinite), clues(extRef.take(4).toSeq, extGpu.take(4).toSeq))
    assert(relativeError(extGpu, extRef) < 1e-4, clues(extRef.take(4).toSeq, extGpu.take(4).toSeq))

    // 4. All-zero Q/K with positive eps produces finite zeros on both backends.
    val zeros = new Array[Float](rows * mixedDim)
    val zeroGpu = runWith(gpu, zeros, unitGate, zeroBeta, Array.fill(rows * valueHeads)(-1000f), passTaps, Array.fill(valueHeads)(0f), Array.fill(valueHeads)(-1f), onesGain)
    assert(zeroGpu.forall(_ == 0f))

    // 5. Empty passes (no runs or zero-length span) and non-positive shortConv kernel are handled cleanly.
    val b = gpu
    val emptyBuf = b.alloc(mixedDim)
    val emptyOut = b.alloc(valueDim)
    val emptyMem = b.memory(1, shape.memory)
    val emptyW   = b.DeltaWeights(
      b.weight(f32Tensor("taps", mixedDim, kernel, passTaps)),
      b.weight(f32Tensor("dt", 1, valueHeads, Array.fill(valueHeads)(0f))),
      b.weight(f32Tensor("a", 1, valueHeads, Array.fill(valueHeads)(-1f))),
      b.weight(f32Tensor("gain", 1, headDim, onesGain)),
    )
    b.deltaNet(emptyBuf, emptyOut, emptyBuf, emptyBuf, Seq.empty, 0, emptyW, shape, 1e-6f, emptyOut)
    b.deltaNet(emptyBuf, emptyOut, emptyBuf, emptyBuf, Seq(b.Continued(emptyMem, Span(0, 0, 0))), 0, emptyW, shape, 1e-6f, emptyOut)
    val shortTaps = b.weight(f32Tensor("st", 4, 1, Array.fill(4)(1f)))
    b.shortConv(emptyBuf, Seq.empty, 0, shortTaps, 4, 1, emptyOut)
    b.shortConv(emptyBuf, Seq(b.Continued(emptyMem, Span(0, 0, 0))), 0, shortTaps, 4, 1, emptyOut)
    intercept[IllegalArgumentException](b.shortConv(emptyBuf, Seq(b.Continued(emptyMem, Span(0, 1, 0))), 0, shortTaps, 4, 0, emptyOut))
  }

  // The second case has larger values in the other columns, and no later chunk that repeats the strip.
  for (rows, beside) <- Seq(65 -> 1e-36f, 64 -> 1e-33f) do
    test(s"tiny normal values beside values of $beside survive $rows rows without overflowing a reciprocal") {
      val shape = DeltaShape(1, 1, 128, 1)
      val in = Inputs(shape, rows, 478)
      for i <- in.mixed.indices do
        val column = i % shape.mixedDim - 2 * shape.keyDim
        in.mixed(i) = if column < 0 then 1f else if column < 64 then 1e-36f else beside
      val pass = Seq(Seq((0, 0, rows)))
      val want = outputs(cpu, in, pass)
      val got = outputs(gpu, in, pass)
      assert(got.forall(_.isFinite), clues(got.take(4).toSeq))
      for columns <- Seq(0 until 64, 64 until 128) do
        val at = for row <- 0 until rows; column <- columns yield row * shape.valueDim + column
        val peak = at.iterator.map(i => want(i).abs).max
        assert(peak > 0f)
        val error = at.iterator.map(i => math.abs(got(i).toDouble - want(i))).max / peak
        assert(error < 0.005, clues(columns, error))
    }

  test("a late value outlier cannot erase the earlier outputs of a chunk") {
    val shape = DeltaShape(1, 1, 128, 1)
    val rows = 193
    val in = Inputs(shape, rows, 478)
    // End the second chunk with an outlier in each column tile. Then read the
    // committed state with a fresh chunk and again with a single decode step.
    for col <- Seq(0, 127) do
      val at = 2 * shape.keyDim + col
      val tap = in.taps.data.get(java.lang.foreign.ValueLayout.JAVA_FLOAT, at * 4L)
      in.mixed(127 * shape.mixedDim + at) = 1e15f / tap
    val passes = Seq(Seq((0, 0, 128)), Seq((0, 128, 64)), Seq((0, 192, 1)))
    val expected = outputs(cpu, in, passes)
    val actual = outputs(gpu, in, passes)
    assert(actual.forall(_.isFinite))
    for (start, end) <- Seq(0 -> 127, 127 -> 128, 128 -> 192, 192 -> rows) do
      def part(data: Array[Float]) = data.slice(start * shape.valueDim, end * shape.valueDim)
      val error = relativeError(part(actual), part(expected))
      assert(error < 0.005, clues(start, end, error))
  }

  test("chunked prompt delta rule agrees with CPU reference and token-by-token decode across odd lengths and long prompts") {
    val shape = DeltaShape(4, 8, 128, 4)
    for rows <- Seq(64, 137, 533) do
      val in    = Inputs(shape, rows, 300 + rows)
      val whole = Seq(Seq((0, 0, rows)))
      val ref   = outputs(cpu, in, whole)
      val got   = outputs(gpu, in, whole)
      assert(got.forall(_.isFinite), s"$rows rows: non-finite output")
      val err = relativeError(got, ref)
      assert(err < 2e-3, s"$rows rows vs CPU: relative error $err")
      // Agreement between chunked prompt pass and token-by-token decode on the same input.
      if rows <= 137 then
        val stepwise = (0 until rows).map(r => Seq((0, r, 1)))
        val decoded  = outputs(gpu, in, stepwise)
        val stepErr  = relativeError(got, decoded)
        assert(stepErr < 2e-3, s"$rows rows chunked vs stepwise: relative error $stepErr")
    // Mixed batch: one chunked prompt stretch next to a single-token decode stretch in one pass.
    val mixedRows = 80
    val inMixed   = Inputs(shape, mixedRows, 901)
    val alone     = outputs(gpu, inMixed, Seq(Seq((0, 0, 72)), Seq((1, 72, 1)), Seq((2, 73, 7))))
    val together  = outputs(gpu, inMixed, Seq(Seq((0, 0, 72), (1, 72, 1), (2, 73, 7))))
    assert(relativeError(together, alone) < 1e-5)
  }

  test("Flash Next's sigmoid-gated delta rule agrees with the CPU for 65 rows together and one at a time") {
    val device = gpu
    val in = Inputs(flashNext, 65, 365)
    val whole = Seq(Seq((0, 0, in.rows)))
    val expected = outputs(cpu, in, whole)
    val prompt = outputs(device, in, whole)
    val decoded = outputs(device, in, (0 until in.rows).map(r => Seq((0, r, 1))))
    assert(expected.exists(_ != 0f) && expected.forall(_.isFinite))
    assert(prompt.forall(_.isFinite) && decoded.forall(_.isFinite))
    val promptError = relativeError(prompt, expected)
    val decodeError = relativeError(decoded, expected)
    val stepError = relativeError(prompt, decoded)
    assert(promptError < 2e-3, clues(promptError))
    assert(decodeError < 2e-4, clues(decodeError))
    assert(stepError < 2e-3, clues(stepError))
  }

  private val small = DeltaShape(4, 8, 64, 4)

  for (name, backend) <- Seq[(String, () => Backend)]("reference" -> (() => cpu), "device" -> (() => gpu)) do
    test(s"a sequence in pieces is the sequence at once ($name)") {
      val rows  = 23
      val in    = Inputs(small, rows, 7)
      val whole = outputs(backend(), in, Seq(Seq((0, 0, rows))))
      // Pieces shorter and longer than the convolution reaches back.
      for cuts <- Seq(Seq(1, 2, 3, 4), Seq(5, 6, 20), Seq.range(1, rows)) do
        val edges  = 0 +: cuts :+ rows
        val pieces = edges.zip(edges.drop(1)).map((from, until) => Seq((0, from, until - from)))
        val err    = relativeError(outputs(backend(), in, pieces), whole)
        assert(err < 1e-5, s"cut at $cuts: relative error $err")
    }

    test(s"sequences that share a pass do not see each other ($name)") {
      // Three sequences of 8, 1 and 5 rows; then the same in two passes each.
      val (rows, in)  = (14, Inputs(small, 14, 11))
      val alone       = outputs(backend(), in, Seq(Seq((0, 0, 8)), Seq((1, 8, 1)), Seq((2, 9, 5))))
      val together    = outputs(backend(), in, Seq(Seq((0, 0, 8), (1, 8, 1), (2, 9, 5))))
      assert(relativeError(together, alone) < 1e-6)
      // A sequence continued in a later pass, at other rows of the buffers, next to a new one.
      val first       = outputs(backend(), in, Seq(Seq((0, 0, 8))))
      val continued   = outputs(backend(), in, Seq(Seq((0, 0, 3)), Seq((0, 3, 5), (1, 8, 6))))
      assert(relativeError(continued.take(first.length), first) < 1e-5)
      assertEquals(rows, 14)
    }

    test(s"a memory can be copied and cleared, and layers keep their own ($name)") {
      val b    = backend()
      val rows = 6
      val in   = Inputs(small, 2 * rows, 13)
      import in.*, in.shape.*
      val bufs = Seq(mixed, gate, beta, alpha).map { values =>
        val buf = b.alloc(values.length)
        b.write(buf, values, values.length)
        buf
      }
      val out     = b.alloc(2 * rows * valueDim)
      val weights = b.DeltaWeights(b.weight(taps), b.weight(decayBias), b.weight(decayFactor), b.weight(gain))
      val (live, kept) = (b.memory(3, shape.memory), b.memory(3, shape.memory))
      def step(memory: b.Memory, slot: Int, row0: Int): Array[Float] =
        b.deltaNet(bufs(0), bufs(1), bufs(2), bufs(3), Seq(b.Continued(memory, Span(row0, rows, 0))), slot, weights, shape, 1e-6f, out)
        val read = new Array[Float](rows * valueDim)
        b.read(out, row0 * valueDim, read)
        read
      val fresh = step(live, 0, 0)
      // Another layer of the same memory has seen nothing yet.
      assert(relativeError(step(live, 2, 0), fresh) < 1e-6)
      b.remember(live, kept)
      val after = step(live, 0, rows)
      assert(relativeError(after, step(b.memory(3, shape.memory), 0, rows)) > 1e-3, "what came before has to matter")
      // Going back to the copy gives the same continuation; clearing gives the beginning.
      b.remember(kept, live)
      assert(relativeError(step(live, 0, rows), after) < 1e-6)
      b.clear(live)
      assert(relativeError(step(live, 0, 0), fresh) < 1e-6)
    }

  /** The convolution's output for `rows` rows taken as the given passes of stretches. */
  private def convolved(b: Backend, dim: Int, kernel: Int, rows: Int, passes: Seq[Seq[(Int, Int, Int)]], seed: Long = 31): Array[Float] =
    val bcx  = randomVector(rows * 3 * dim, seed)
    val taps = b.weight(f32Tensor("taps", dim, kernel, randomVector(dim * kernel, seed + 1, 0.5f)))
    val (in, out) = (b.alloc(bcx.length), b.alloc(rows * dim))
    b.write(in, bcx, bcx.length)
    val memories = passes.flatten.map(_(0)).distinct.map(_ -> b.memory(3, scallama.backend.MemorySize(0, (kernel - 1) * dim))).toMap
    for pass <- passes do
      b.shortConv(in, pass.map((sequence, row0, n) => b.Continued(memories(sequence), Span(row0, n, 0))), 2, taps, dim, kernel, out)
    val read = new Array[Float](rows * dim)
    b.read(out, 0, read)
    read

  test("the short convolution: the device against the reference, pieces against the whole, sequences side by side") {
    for (dim, kernel) <- Seq((2048, 7), (1024, 3), (96, 2)) do
      val rows     = 19
      val whole    = Seq(Seq((0, 0, rows)))
      val expected = convolved(cpu, dim, kernel, rows, whole)
      assert(expected.exists(_ != 0f))
      for backend <- Seq[() => Backend](() => cpu, () => gpu) do
        assert(relativeError(convolved(backend(), dim, kernel, rows, whole), expected) < 1e-5, s"$dim x $kernel")
        // Pieces shorter and longer than the convolution reaches back.
        for cuts <- Seq(Seq(1, 2, 3), Seq(8, 9, 17), Seq.range(1, rows)) do
          val edges = 0 +: cuts :+ rows
          assert(relativeError(convolved(backend(), dim, kernel, rows, edges.zip(edges.drop(1)).map((from, until) => Seq((0, from, until - from)))), expected) < 1e-5, s"cut at $cuts")
        // Three sequences in one pass, and the same each in a pass of its own.
        val apart    = Seq(Seq((0, 0, 8)), Seq((1, 8, 1)), Seq((2, 9, 10)))
        val together = Seq(apart.flatten)
        assert(relativeError(convolved(backend(), dim, kernel, rows, together), convolved(cpu, dim, kernel, rows, apart)) < 1e-5)
        // A sequence that goes on next to a new one.
        val continued = convolved(backend(), dim, kernel, rows, Seq(Seq((0, 0, 3)), Seq((0, 3, 5), (1, 8, 11))))
        assert(relativeError(continued.take(8 * dim), expected.take(8 * dim)) < 1e-5)
  }

  test("causal short convolution carries history between stretches in one device pass") {
    val b: Backend = gpu
    val bcx = Array(2f, 1f, 1f, 3f, 1f, 1f)
    val (in, out) = (b.alloc(bcx.length), b.alloc(2))
    b.write(in, bcx, bcx.length)
    val memory = b.memory(1, MemorySize(0, 1))
    // Read only the preceding row's product, with a gate of one on both rows.
    val taps = b.weight(f32Tensor("taps", 1, 2, Array(1f, 0f)))
    val runs = Seq(b.Continued(memory, Span(0, 1, 0)), b.Continued(memory, Span(1, 1, 1)))
    b.shortConv(in, runs, 0, taps, 1, 2, out)
    val read = new Array[Float](2)
    b.read(out, 0, read)
    assertEquals(read.toSeq, Seq(0f, 2f))
  }

  test("the short convolution of a stretch read as a whole is centred on each row") {
    val (dim, kernel, rows) = (64, 3, 9)
    val bcx  = randomVector(rows * 3 * dim, 51)
    val taps = randomVector(dim * kernel, 52)
    def run(b: Backend): Array[Float] =
      val (in, out) = (b.alloc(bcx.length), b.alloc(rows * dim))
      b.write(in, bcx, bcx.length)
      val memory = b.memory(1, scallama.backend.MemorySize(0, (kernel - 1) * dim))
      // Two stretches side by side, neither seeing the other.
      b.shortConv(in, Seq(b.Continued(memory, Span(0, 5, 0, causal = false)), b.Continued(memory, Span(5, 4, 0, causal = false))), 0, b.weight(f32Tensor("taps", dim, kernel, taps)), dim, kernel, out)
      val read = new Array[Float](rows * dim)
      b.read(out, 0, read)
      read
    val expected = run(cpu)
    // By hand, for a row inside a stretch and for the first row of the second one.
    def product(row: Int, c: Int) = bcx(row * 3 * dim + c) * bcx(row * 3 * dim + 2 * dim + c)
    def gate(row: Int, c: Int)    = bcx(row * 3 * dim + dim + c)
    assertEqualsFloat(expected(2 * dim + 7), gate(2, 7) * (product(1, 7) * taps(7 * 3) + product(2, 7) * taps(7 * 3 + 1) + product(3, 7) * taps(7 * 3 + 2)), 1e-4f)
    assertEqualsFloat(expected(5 * dim + 7), gate(5, 7) * (product(5, 7) * taps(7 * 3 + 1) + product(6, 7) * taps(7 * 3 + 2)), 1e-4f)
    assert(relativeError(run(gpu), expected) < 1e-5)
  }

  test("a gate per head on the device agrees with the reference") {
    val (units, width) = (48, 128)
    val run = (b: Backend) =>
      val (x, gate) = (b.alloc(units * width), b.alloc(units))
      b.write(x, randomVector(units * width, 41), units * width)
      b.write(gate, randomVector(units, 42, 3f), units)
      b.gateBy(x, gate, units, width)
      val out = new Array[Float](units * width)
      b.read(x, 0, out)
      out
    assert(relativeError(run(gpu), run(cpu)) < 1e-5)
  }

  test("unzip and gateBy on the device agree with the reference") {
    for (units, width) <- Seq((8, 256), (3, 40), (1024, 64)) do
      val pairs = randomVector(2 * units * width, 21)
      val run = (b: Backend) =>
        val (in, first, second) = (b.alloc(pairs.length), b.alloc(units * width), b.alloc(units * width))
        b.write(in, pairs, pairs.length)
        b.unzip(in, units, width, first, second)
        b.gateBy(first, second, units * width, 1)
        val (gated, gates) = (new Array[Float](units * width), new Array[Float](units * width))
        b.read(first, 0, gated)
        b.read(second, 0, gates)
        (gated, gates)
      val (expected, gates) = run(cpu)
      assertEquals(gates.toSeq.take(width), pairs.toSeq.slice(width, 2 * width))
      val (actual, sameGates) = run(gpu)
      assert(relativeError(actual, expected) < 1e-5)
      assertEquals(sameGates.toSeq, gates.toSeq)
  }

  // ---- whole models from the local Ollama store ----

  private val Model = "qwen3.5:0.8b"

  private def available(model: String = Model): Unit =
    assume(ModelStore.resolve(model).isRight, s"model $model is not available locally")
    assume(hasCuda, "no CUDA device")

  test("LFM3 answers, comes back to where turns ended, and decodes requests together as it does alone") {
    val lfm = "lfm3:1.7b"
    available(lfm)
    val system    = Message(Role.System, "You answer in one short sentence.")
    val questions = Seq("What is the capital of France?", "What is the capital of Italy?", "Name three uses of copper.")
    val requests  = questions.map(q => chat(system, Message(Role.User, q)))
    Using.resource(Engine.load(lfm, exact.copy(parallel = 3))) { engine =>
      val alone = requests.map(engine.complete(_)().ok)
      assert(alone.head.text.contains("Paris") && alone(1).text.contains("Rome"), alone.map(_.text))
      assertEquals(alone.head.cachedTokens, 0)
      // The second question found the system prompt read; a repeated one its whole last turn.
      assert(alone(1).cachedTokens > 0 && alone(1).cachedTokens < alone(1).promptTokens, alone(1))
      val again = engine.complete(requests.head)().ok
      assertEquals(again.text, alone.head.text)
      val together = requests.map(r => Future(engine.complete(r)().ok)).map(Await.result(_, Duration(2, "min")))
      assertEquals(together.map(_.text), alone.map(_.text))
    }
    Using.resource(Engine.load(lfm, exact))(fresh => assertEquals(fresh.complete(requests(2))().ok.text, Using.resource(Engine.load(lfm, exact.copy(parallel = 3)))(e => e.complete(requests(2))().ok.text)))
  }

  test("the LFM3-Audio terminal writes the same answer as the chat response reader") {
    val model = "lfm3-audio:2b"
    available(model)
    val prompt: Prompt.Chat = Prompt.Chat(Seq(Message(Role.User, "What is the capital of France? Answer in one short sentence.")))
    Using.resource(Engine.load(model, EngineOptions())) { engine =>
      val terminal = new StringBuilder
      val result = Chat.complete(engine, CompletionRequest(prompt, SamplingParams.Greedy, maxTokens = 1500), showReasoning = false)(part => terminal ++= part).ok
      val answer = Chat.said(engine.reader(prompt), result).content
      assert(answer.contains("Paris") && !answer.contains("<think>") && !answer.contains("</think>"), answer)
      assertEquals(terminal.result(), answer)
    }
  }

  private def chat(messages: Message*) = CompletionRequest(Prompt.Chat(messages), SamplingParams.Greedy, maxTokens = 24)

  // Exact mode, so that an answer does not depend on how the rows of its prompt were batched.
  private val exact = EngineOptions(exact = true, contextSize = 1024)

  test("Qwen3.5 answers, and a session comes back to where turns ended") {
    available()
    val system = Message(Role.System, "You answer in one short sentence.")
    val france = Message(Role.User, "What is the capital of France?")
    val italy  = Message(Role.User, "What is the capital of Italy?")
    def fresh(request: CompletionRequest) = Using.resource(Engine.load(Model, exact))(_.complete(request)().ok.text)
    Using.resource(Engine.load(Model, exact)) { engine =>
      val first = engine.complete(chat(system, france))().ok
      assert(first.text.contains("Paris"), first.text)
      assertEquals(first.cachedTokens, 0)
      // The final prompt mark restores the recurrent state for an exact repeat.
      val again = engine.complete(chat(system, france))().ok
      assertEquals(again.text, first.text)
      assertEquals(again.cachedTokens, again.promptTokens)
      // Another question behind the same system prompt: from the end of that.
      val other = engine.complete(chat(system, italy))().ok
      assert(other.text.contains("Rome"), other.text)
      assert(other.cachedTokens > 0 && other.cachedTokens < again.cachedTokens, other)
      assertEquals(other.text, fresh(chat(system, italy)))
      // The conversation goes on: what was read of it stays read.
      val longer = chat(system, italy, Message(Role.Assistant, other.text), Message(Role.User, "And of Spain?"))
      val third  = engine.complete(longer)().ok
      assert(third.text.contains("Madrid"), third.text)
      assert(third.cachedTokens > other.cachedTokens, third)
      assertEquals(third.text, fresh(longer))
      // Something else entirely starts over.
      val unrelated = engine.complete(chat(Message(Role.User, "Name a prime number between ten and twenty.")))().ok
      assertEquals(unrelated.cachedTokens, 0)
      // And the first conversation is answered as it was, from the beginning or not.
      assertEquals(engine.complete(chat(system, france))().ok.text, first.text)
    }
  }

  test("Qwen3.5: requests decoded together give the answers they give alone") {
    available()
    val questions = Seq("Explain in two sentences why the sky is blue.", "Name three uses of copper.", "Describe a bicycle in one sentence.", "What do bees make?")
    val requests  = questions.map(q => chat(Message(Role.User, q)).copy(maxTokens = 40))
    Using.resource(Engine.load(Model, exact.copy(parallel = 4))) { engine =>
      val alone    = requests.map(engine.complete(_)().ok.text)
      val together = requests.reverse.map(r => Future(engine.complete(r)().ok)).map(Await.result(_, Duration(2, "min"))).map(_.text).reverse
      assert(alone.forall(_.nonEmpty))
      assertEquals(together, alone)
    }
    // And on new sessions, where every prompt is read from the beginning in a shared pass.
    Using.resource(Engine.load(Model, exact.copy(parallel = 4))) { engine =>
      val together = requests.map(r => Future(engine.complete(r)().ok)).map(Await.result(_, Duration(2, "min"))).map(_.text)
      Using.resource(Engine.load(Model, exact))(single => assertEquals(together, requests.map(single.complete(_)().ok.text)))
    }
  }
