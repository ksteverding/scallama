package scallama

import scallama.backend.{Activation, AxisPositions, Backend, ByDistance, CpuBackend, EarlyLaunches, Loudness, RopePairing, Rotation, Span}
import scallama.gguf.{GgmlType, TensorInfo}
import Fixtures.*

/** Checks every CUDA operation against the CPU reference on the same inputs. */
class BackendSuite extends CardSuite:
  /** The two layouts in which every pair rotates. */
  private val everyPairTurns = Seq(RopePairing.SplitHalf, RopePairing.Adjacent)

  private val cpu = CpuBackend()

  test("G20-002 rotary pairs preserve the SplitFront tail") {
    val quarter = Math.PI / 2
    val full = Array.fill(3)(quarter)
    def turn(pairing: RopePairing, frequencies: Array[Double]) =
      val row = Array(1f, 2f, 3f, 4f, 5f, 6f)
      cpu.prepareQueries(row, Span(0, 1, 1), 1, row.length, None, 1e-6f, Rotation(frequencies, pairing))
      row.toList
    assertEquals(turn(RopePairing.Adjacent, full), List(-2f, 1f, -4f, 3f, -6f, 5f))
    assertEquals(turn(RopePairing.SplitHalf, full), List(-4f, -5f, -6f, 1f, 2f, 3f))
    val front = RopePairing.SplitFront(4)
    val expected = List(-3f, -4f, 1f, 2f, 5f, 6f)
    assertEquals(turn(front, Array(quarter, quarter, 0.0)), expected)
    // A backend may require the caller to supply a zero-frequency tail.
    try assertEquals(turn(front, full), expected)
    catch case _: IllegalArgumentException => ()
  }

  test("G20-003 CPU expert registration rejects impossible route counts") {
    val tensor = f32Tensor("experts", 2, 1, Array(1f, 2f)).copy(shape = IArray(2, 1, 1))
    for used <- Seq(0, 3) do
      intercept[IllegalArgumentException](cpu.experts(tensor, tensor, tensor, used))
      intercept[IllegalArgumentException](cpu.experts(tensor, tensor, tensor, used, None))
  }

  test("G20-010 one-tap recurrent convolutions use the current row") {
    import scallama.backend.{DeltaShape, MemorySize}
    import scala.util.{Success, Try}
    def weight(rows: Int, cols: Int, data: Float*) = cpu.weight(f32Tensor("taps", rows, cols, data.toArray))
    val span = Span(0, 2, 0)
    val out = cpu.alloc(2)
    val memory = cpu.memory(1, MemorySize(0, 0))
    val short = Try {
      cpu.shortConv(Array(2f, 3f, 5f, 1f, -2f, 4f), Seq(cpu.Continued(memory, span)), 0, weight(1, 1, 7f), 1, 1, out)
      out.toList
    }

    // Adding a zero tap for the previous row leaves both outputs and the delta matrix unchanged.
    def delta(kernel: Int, taps: Float*) =
      val shape = DeltaShape(1, 1, 1, kernel)
      val state = cpu.memory(1, shape.memory)
      val weights = cpu.DeltaWeights(weight(3, kernel, taps*), weight(1, 1, 0f), weight(1, 1, -1f), weight(1, 1, 1f))
      cpu.deltaNet(Array(1f, 2f, 3f, 2f, 1f, -1f), Array(1f, 2f), Array(0f, 0f), Array(0f, 0f),
        Seq(cpu.Continued(state, span)), 0, weights, shape, 1e-6f, out)
      (out.toList, state.maps(0).toList)
    val oneTap = Try(delta(1, 1f, 2f, 3f))
    val padded = delta(2, 0f, 1f, 0f, 2f, 0f, 3f)
    assertEquals((short, oneTap), (Success(List(210f, -56f)), Success(padded)))
  }

  test("G20-012 projection bounds are validated at load") {
    import MadeUpGguf.Tensor
    import scallama.backend.Clamped
    import scallama.gguf.GgufError
    def scalar(name: String, value: Float) = Tensor(name, Seq(1), f32 = Seq(value))
    val matrix = Tensor("proj.weight", Seq(1, 1), f32 = Seq(2f))
    val bad = for
      side <- Seq("input", "output")
      (kind, lo, hi) <- Seq(("reversed", 2f, 1f), ("nanmin", Float.NaN, 1f), ("nanmax", 2f, Float.NaN))
    yield
      val name = s"$side.$kind"
      name -> Seq(matrix.copy(name = s"$name.weight"), scalar(s"$name.${side}_min", lo), scalar(s"$name.${side}_max", hi))
    val valid = Seq(matrix, scalar("proj.input_min", 2f), scalar("proj.output_max", 3f))
    MadeUpGguf.withFile(Nil, valid ++ bad.flatMap(_._2)) { file =>
      def load(name: String) = Clamped[cpu.type](cpu, file, name)(cpu.weight(file.tensor(s"$name.weight")), 1, cpu.alloc(1))
      val in = Array(1f)
      val out = cpu.alloc(1)
      load("proj")(in, 1, 1, out)
      assertEquals((in.head, out.head), (1f, 3f))
      for (name, _) <- bad do
        try
          val _ = load(name)
          fail(s"loaded $name bounds")
        catch case _: IllegalArgumentException | _: GgufError => ()
    }
  }

  test("G20-014 preparation preserves the work failure when completion throws") {
    import scallama.backend.StartProgress
    val work = new IllegalStateException("work")
    val finish = new IllegalStateException("finish")
    var finishes = 0
    val listener = new StartProgress:
      def started(step: StartProgress.Step, total: Option[Long]): Unit = ()
      def advanced(step: StartProgress.Step, by: Long): Unit = ()
      def finished(step: StartProgress.Step): Unit =
        finishes += 1
        throw finish
    val caught = intercept[IllegalStateException](listener.during(StartProgress.Step.Weights)(throw work))
    assertEquals(finishes, 1)
    assert(caught eq work)
    assertEquals(caught.getSuppressed.toList, List[Throwable](finish))
  }

  // The device in exact mode and as the engine uses it, opened when a test first needs them. A
  // backend keeps every buffer and cache a test allocates until it is closed, so they are
  // closed and opened anew once together they hold more than a share of the card: the suite
  // then needs the card's memory for its largest test, not for all of them (an 8 GB card
  // could not run it when each test's buffers stayed). Both are released after the suite.
  private var opened = List.empty[scallama.cuda.CudaBackend]
  private def open(exact: Boolean): Option[scallama.cuda.CudaBackend] =
    Option.when(hasCuda) {
      val backend = scallama.cuda.CudaBackend(exact = exact)
      opened ::= backend
      freeAtStart = backend.deviceMemory.map(_.free) // what the card has with this backend open and empty
      backend
    }
  private var exactDevice    = Option.empty[Option[scallama.cuda.CudaBackend]]
  private var defaultDevice  = Option.empty[Option[scallama.cuda.CudaBackend]]
  private def cudaExact      = exactDevice.getOrElse { val b = open(exact = true); exactDevice = Some(b); b }
  private def cuda           = defaultDevice.getOrElse { val b = open(exact = false); defaultDevice = Some(b); b }

  /** What the suite may leave on the card between two tests: a sixteenth of it, at most 512 MiB. */
  private def keptBetweenTests(total: Long): Long = math.min(total / 16, 512L << 20)
  private var freeAtStart = Option.empty[Long]

  override def afterEach(context: AfterEach): Unit =
    for backend <- opened.headOption; use <- backend.deviceMemory; start <- freeAtStart do
      // Held by what the tests allocated since the last backend was opened.
      if start - use.free > keptBetweenTests(use.total) then
        opened.foreach(_.close())
        opened = Nil
        exactDevice = None
        defaultDevice = None

  private lazy val hasIntegerTiles = scala.util.Using.resource(new scallama.cuda.Driver())(_.hasIntegerTensorCores)
  private lazy val hasBlas = scala.util.Using.resource(new scallama.cuda.Driver()) { driver =>
    scala.util.Try(scala.util.Using.resource(new scallama.cuda.Cublas(driver))(_ => ())).isSuccess
  }
  override def afterAll(): Unit = opened.foreach(_.close())

  private def gpu = { assume(cudaExact.isDefined, "no CUDA device"); cudaExact.get }

  /** Runs `op` on a backend with `inputs` loaded into buffers and returns the first `outElems`
    * values of the buffer `op` returns.
    */
  private def run(b: Backend, inputs: Seq[Array[Float]], outElems: Int)(op: (b.type, Seq[b.Buf]) => b.Buf): Array[Float] =
    val bufs = inputs.map { in =>
      val buf = b.alloc(in.length)
      b.write(buf, in, in.length)
      buf
    }
    val out = new Array[Float](outElems)
    b.read(op(b, bufs), 0, out)
    out

  /** The GPU as the engine uses it: float16 cache, integer kernels. */
  private def gpuDefault = { assume(cuda.isDefined, "no CUDA device"); cuda.get }

  private def compare(inputs: Seq[Array[Float]], outElems: Int, tolerance: Double = 1e-5, device: => Backend = gpu)(
      op: (b: Backend) => (Seq[b.Buf]) => b.Buf
  ): Unit =
    val expected = run(cpu, inputs, outElems)((b, bufs) => op(b)(bufs))
    val actual   = run(device, inputs, outElems)((b, bufs) => op(b)(bufs))
    val err      = relativeError(actual, expected)
    assert(err < tolerance, s"relative error $err exceeds $tolerance")

  test("layer normalization, bias and activation") {
    for (n, dim) <- Seq((3, 1024), (48, 128), (2, 4096)) do
      val gain = f32Tensor("gain", 1, dim, randomVector(dim, 1))
      val bias = f32Tensor("bias", 1, dim, randomVector(dim, 3))
      compare(Seq(randomVector(n * dim, 2).map(_ + 0.7f), new Array[Float](n * dim)), n * dim, 1e-4) { b => bufs =>
        b.layerNorm(bufs(0), b.weight(gain), b.weight(bias), n, dim, 1e-6f, bufs(1))
        b.addBias(bufs(1), b.weight(bias), n, dim)
        b.activate(bufs(1), n * dim, Activation.Gelu)
        b.activate(bufs(1), n * dim, Activation.Relu)
        b.layerNorm(bufs(1), b.weight(gain), b.weight(bias), n, dim, 1e-6f, bufs(1)) // in place
        bufs(1)
      }
  }

  test("singleton QKV biases and independent optional biases") {
    val b = gpu
    val widths = Seq(319, 73, 73)
    val biases = widths.zipWithIndex.map((w, i) => randomVector(w, 10 + i))
    val weights = biases.map(a => b.weight(f32Tensor("bias", 1, a.length, a)))
    for n <- Seq(1, 3); present <- Seq(Set(0, 1, 2), Set(1)) do
      val inputs = widths.zipWithIndex.map((w, i) => randomVector(n * w, i))
      val bufs = inputs.map { a => val buf = b.alloc(a.length); b.write(buf, a, a.length); buf }
      b.qkvBias(bufs(0), bufs(1), bufs(2), n, widths.head, widths(1), weights.indices.map(i => Option.when(present(i))(weights(i))))
      for i <- widths.indices do
        val got = new Array[Float](inputs(i).length)
        b.read(bufs(i), 0, got)
        val expected = inputs(i).indices.map(j => if present(i) then inputs(i)(j) + biases(i)(j % widths(i)) else inputs(i)(j))
        assertEquals(got.toSeq, expected)
  }

  test("a convolution of three by three over a grid, and the plain product and exact GELU") {
    for (columns, rows, width) <- Seq((7, 5, 64), (1, 1, 32), (30, 22, 1024)) do
      val taps = f32Tensor("taps", width, 9, randomVector(width * 9, 91))
      compare(Seq(randomVector(rows * columns * width, 92), new Array[Float](rows * columns * width)), rows * columns * width, 1e-5) { b => bufs =>
        b.gridConv(bufs(0), columns, rows, width, b.weight(taps), bufs(1))
        bufs(1)
      }
    // In steps of two, as sound encoders begin: all channels into each, or each on its own,
    // a whole grid or rows from inside one.
    for (rows, columns, in, out, perChannel, offset) <- Seq((11, 16, 3, 8, false, -1), (10, 7, 16, 16, true, -1), (9, 8, 16, 4, false, 0), (1, 1, 2, 2, true, -1)) do
      val made = if offset < 0 then (rows + 1) / 2 else (rows - 1) / 2
      val taps = f32Tensor("taps", out, if perChannel then 9 else 9 * in, randomVector(out * 9 * (if perChannel then 1 else in), 95))
      val size = made * ((columns + 1) / 2) * out
      compare(Seq(randomVector(rows * columns * in, 96), new Array[Float](size)), size, 1e-5) { b => bufs =>
        b.halvingConv(bufs(0), rows, columns, in, b.weight(taps), out, perChannel, offset, made, bufs(1))
        bufs(1)
      }
    // One cell alone keeps its value times the middle tap.
    val alone = run(cpu, Seq(Array(2f, -3f), new Array[Float](2)), 2) { (b, bufs) =>
      b.gridConv(bufs(0), 1, 1, 2, b.weight(f32Tensor("taps", 2, 9, Array.tabulate(18)(i => if i % 9 == 4 then 0.5f else 9f))), bufs(1))
      bufs(1)
    }
    assertEquals(alone.toSeq, Seq(1f, -1.5f))
    compare(Seq(randomVector(999, 93), randomVector(999, 94)), 999, 1e-5) { b => bufs =>
      b.gated(bufs(0), bufs(1), 999, Activation.Linear)
      b.activate(bufs(0), 999, Activation.GeluErf)
      bufs(0)
    }
  }

  test("a spectrogram: frames taken apart into frequencies and summed up in bands") {
    // A frame whose size is a power of two and one whose size is not, every kind of loudness.
    for (size, hop, frames, bands, loudness) <- Seq((512, 160, 20, 128, Loudness.LogMagnitude(1e-3)), (400, 160, 300, 80, Loudness.LogPower(1e-12)), (64, 7, 3, 5, Loudness.LogPowerAnd(1e-7))) do
      val bins    = size / 2 + 1
      val window  = f32Tensor("window", 1, size, randomVector(size, 61).map(Math.abs))
      val filters = f32Tensor("bands", bands, bins, randomVector(bands * bins, 62).map(v => Math.max(0f, v)))
      // The second half of the sound is silent, where the floor of the loudness shows.
      val sound = randomVector((frames - 1) * hop + size, 63).zipWithIndex.map((v, i) => if i > frames * hop / 2 then 0f else v)
      compare(Seq(sound, new Array[Float](frames * bands)), frames * bands, 1e-4) { b => bufs =>
        b.spectrogram(bufs(0), frames, hop, size, b.weight(window), b.weight(filters), bands, loudness, bufs(1))
        bufs(1)
      }
  }

  test("a convolution along rows, and attention by distance") {
    for (n, width, kernel, behind) <- Seq((40, 96, 5, 4), (17, 300, 9, 4), (1, 8, 3, 1)) do
      val taps = f32Tensor("taps", width, kernel, randomVector(width * kernel, 71))
      compare(Seq(randomVector(n * width, 72), new Array[Float](n * width)), n * width, 1e-5) { b => bufs =>
        b.rowConv(bufs(0), n, width, b.weight(taps), kernel, behind, bufs(1))
        bufs(1)
      }
    // The rows before, with a gain and a cap; all rows, more of them than a block has threads;
    // a few rows on either side.
    val cases = Seq((40, 4, 32, 11, 0, 0, Some(5f), true), (300, 2, 48, 300, 300, 299, None, false), (9, 1, 8, 2, 3, 3, None, true))
    for (n, heads, headDim, back, ahead, offset, cap, gained) <- cases do
      val width = heads * headDim
      val how   = ByDistance(heads, headDim, back, ahead, offset, 0.3f, cap)
      val gain  = f32Tensor("gain", 1, headDim, randomVector(headDim, 73).map(_ + 1.5f))
      val inputs = Seq(74, 75, 76, 77).map(randomVector(n * width, _)) ++ Seq(randomVector((offset + n) * width, 78), new Array[Float](n * width))
      compare(inputs, n * width, 1e-4) { b => bufs =>
        b.attendByDistance(bufs(0), bufs(1), bufs(2), bufs(3), bufs(4), n, how, Option.when(gained)(b.weight(gain)), bufs(5))
        bufs(5)
      }
    // A row that reaches only itself takes its own values.
    val alone = run(cpu, Seq(Array(1f, 2f), Array(3f, 4f), Array(5f, 6f), Array(7f, 8f), Array(9f, 1f), new Array[Float](2)), 2) { (b, bufs) =>
      b.attendByDistance(bufs(0), bufs(1), bufs(2), bufs(3), bufs(4), 1, ByDistance(1, 2, 0, 0, 0, 1f, None), None, bufs(5))
      bufs(5)
    }
    assertEquals(alone.toSeq, Seq(7f, 8f))
  }

  test("clamp") {
    compare(Seq(randomVector(4097, 6, 3f)), 4097, 1e-7)(b => bufs => { b.clamp(bufs(0), -1.5f, 0.75f, 4000); bufs(0) })
  }

  test("soft cap") {
    val elems = 1000
    compare(Seq(randomVector(elems, 5).map(_ * 80f)), elems, 1e-4) { b => bufs =>
      b.softCap(bufs(0), 30f, elems)
      bufs(0)
    }
  }

  test("rope with positions on several axes") {
    val (n, heads, headDim) = (5, 3, 64)
    val frequencies = Array.tabulate(headDim / 2)(i => Math.pow(10000.0, -i / 16.0))
    val axes        = Array.tabulate(headDim / 2)(i => if i % 5 == 4 then -1 else i % 3)
    val at          = Array.tabulate(3 * n)(i => 100000 + 37 * i % 91)
    for pairing <- (everyPairTurns :+ RopePairing.SplitFront(32)) do
      compare(Seq(randomVector((n + 2) * heads * headDim, 4)), (n + 2) * heads * headDim, 1e-4) { b => bufs =>
        b.rope(bufs(0), Span(2, n, 7), heads, headDim, frequencies, pairing, Some(AxisPositions(at, axes)))
        bufs(0)
      }
  }

  test("G20-019 RMS normalization keeps a large finite row nonzero") {
    val rows = Array(2f, 3f, 1e20f, -1e20f, 4f, 5f)
    val gain = cpu.weight(f32Tensor("gain", 1, 2, Array(1f, 1f)))
    cpu.rmsNorm(rows, gain, 1, 2, 1e-6f, rows, first = 1)
    assertEquals(rows.take(2).toList, List(2f, 3f))
    assertEquals(rows.drop(4).toList, List(4f, 5f))
    assert(relativeError(rows.slice(2, 4), Array(1f, -1f)) < 1e-6, rows.slice(2, 4).mkString(", "))
  }

  test("rmsNorm on wide and narrow rows") {
    for (n, dim) <- Seq((3, 1024), (48, 128), (1, 5120)) do
      val gain = f32Tensor("gain", 1, dim, randomVector(dim, 1))
      compare(Seq(randomVector(n * dim, 2), new Array[Float](n * dim)), n * dim) { b => bufs =>
        b.rmsNorm(bufs(0), b.weight(gain), n, dim, 1e-6f, bufs(1))
        bufs(1)
      }
  }

  test("rope at small and large positions") {
    val frequencies = Array.tabulate(64)(i => Math.pow(1e6, -2.0 * i / 128))
    for pos0 <- Seq(0, 7, 30000); pairing <- (everyPairTurns :+ RopePairing.SplitFront(64)) do
      // The last three of five rows are rotated; the others must stay as they are.
      compare(Seq(randomVector(5 * 16 * 128, 3)), 5 * 16 * 128, 1e-4) { b => bufs =>
        b.rope(bufs(0), Span(2, 3, pos0), 16, 128, frequencies, pairing)
        bufs(0)
      }
  }

  test("add, scale and gated activations") {
    compare(Seq(randomVector(1000, 4), randomVector(1000, 5)), 1000) { b => bufs => b.add(bufs(0), bufs(1), 1000); bufs(0) }
    compare(Seq(randomVector(1000, 4)), 1000) { b => bufs => b.scale(bufs(0), 0.37f, 1000); bufs(0) }
    for activation <- Activation.values do
      compare(Seq(randomVector(1000, 6, 3f), randomVector(1000, 7)), 1000) { b => bufs =>
        b.gated(bufs(0), bufs(1), 1000, activation)
        bufs(0)
      }
  }

  // Covers, for few rows, the striped kernel (short contexts and shapes the other cannot take)
  // and the kernel that reads each key once (longer contexts, one slice and several), and for
  // many rows the kernel that does a batch at once (heads of 64 and 128, and in its other
  // form of 256 and 512, where a block has only some of the 16 heads) and the batched
  // products (other heads, and the cache of 32-bit floats),
  // each with and without a sliding window. The cache has a narrower layer in front of the
  // tested one, as models with per-layer head sizes do.
  for
    (heads, kvHeads, headDim) <- Seq((16, 8, 128), (40, 8, 128), (16, 1, 512), (8, 4, 256), (10, 2, 64), (6, 2, 40))
    (pos0, n)                 <- Seq((9, 4), (500, 2), (700, 2), (5000, 3), (5000, 8), (9, 20), (300, 40))
    window                    <- Seq(Int.MaxValue, 100, 1) ++ (if pos0 > 4096 then Seq(4500) else if pos0 == 700 then Seq(300) else Nil)
    // The software card takes minutes for the long contexts: one shape stands for all there.
    if !SoftCard.present || pos0 < 5000 || (heads == 16 && headDim == 128 && n == 3)
  do
    test(s"attention, $heads heads on $kvHeads of $headDim, $n rows after $pos0 cached positions, window $window") {
      val positions = if pos0 > 1000 then 8192 else 1024
      val width     = kvHeads * headDim
      // The tested rows come after three rows of another sequence, which must be left alone.
      val lead = 3
      val rows = lead + n
      val inputs = Seq(
        randomVector(rows * heads * headDim, 10), // q
        randomVector(rows * width, 11),           // new k
        randomVector(rows * width, 12),           // new v
        randomVector(pos0 * width, 8),            // cached k
        randomVector(pos0 * width, 9),            // cached v
        new Array[Float](rows * heads * headDim),
      )
      // Both cache formats, which have kernels of their own. The float16 cache and the batched
      // products need the looser bound.
      // Batches are also tried as an image is read: every row attends to all rows of the span.
      for device <- Seq(() => gpu, () => gpuDefault); causal <- (if n > 8 then Seq(true, false) else Seq(true)) do
        compare(inputs, rows * heads * headDim, 2e-3, device()) { b => bufs =>
          val cache = b.kvCache(positions, Seq(64, width))
          val span  = Span(lead, n, pos0, causal)
          b.kvStore(cache, 1, Span(0, pos0, 0), bufs(3), bufs(4))
          b.kvStore(cache, 1, span, bufs(1), bufs(2))
          b.attention(bufs(0), cache, 1, span, heads, kvHeads, headDim, 0.07f, window, bufs(5))
          bufs(5)
        }
    }

  // Which way computes a span's attention is the engine's choice by rows and positions; here
  // each way is taken for sizes the others are chosen for: a batch row by row, a few rows on
  // a long context by the kernel for batches and as batched products.
  for way <- Seq("rows", "products", "kernel") do
    test(s"attention by $way wherever that way exists") {
      assume(hasCuda, "no CUDA device")
      val forced = scallama.cuda.CudaBackend(attentionBy = Some(way))
      try
        for
          (heads, kvHeads, headDim) <- Seq((16, 8, 128), (16, 1, 512), (8, 4, 256), (10, 2, 64), (4, 4, 72))
          (pos0, n, window)         <- Seq((5000, 3, Int.MaxValue), (5000, 8, 4500), (300, 40, 100), (9, 20, Int.MaxValue))
          causal                    <- (if n > 8 then Seq(true, false) else Seq(true))
        do
          val (positions, width) = (if pos0 > 1000 then 8192 else 1024, kvHeads * headDim)
          val inputs = Seq(
            randomVector(n * heads * headDim, 30), randomVector(n * width, 31), randomVector(n * width, 32),
            randomVector(pos0 * width, 33), randomVector(pos0 * width, 34), new Array[Float](n * heads * headDim),
          )
          compare(inputs, n * heads * headDim, 2e-3, forced) { b => bufs =>
            val cache = b.kvCache(positions, Seq(width))
            val span  = Span(0, n, pos0, causal)
            b.kvStore(cache, 0, Span(0, pos0, 0), bufs(3), bufs(4))
            b.kvStore(cache, 0, span, bufs(1), bufs(2))
            b.attention(bufs(0), cache, 0, span, heads, kvHeads, headDim, 0.07f, window, bufs(5))
            bufs(5)
          }
      finally forced.close()
    }

  // Exact products use the same float kernels across the fast-mode batch boundary.
  private val batchSizes = Seq(1, 3, 8, 16)

  for n <- batchSizes do
    test(s"matmul with synthetic F32 weights, batch of $n") {
      val (rows, cols) = (37, 96)
      val w            = f32Tensor("w", rows, cols, randomVector(rows * cols, 13))
      compare(Seq(randomVector(n * cols, 14), new Array[Float](n * rows)), n * rows, 1e-5) { b => bufs =>
        b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
        bufs(1)
      }
    }

  private def firstTensor(tpe: GgmlType): Option[TensorInfo] =
    (quantized.toSeq ++ half.toSeq).flatMap(_.tensors.values).find(t => t.tpe == tpe && t.shape.length == 2 && t.rows <= 4096)

  for tpe <- Seq(GgmlType.F16, GgmlType.Q4_K, GgmlType.Q6_K) do
    for n <- batchSizes do
      test(s"matmul with $tpe weights matches the reference decoder, batch of $n") {
        val t = firstTensor(tpe)
        assume(t.isDefined, s"no local model with $tpe tensors")
        compare(Seq(randomVector(n * t.get.cols, 15), new Array[Float](n * t.get.rows)), n * t.get.rows, 1e-4) { b => bufs =>
          b.matmul(bufs(0), n)(b.weight(t.get) -> bufs(1))
          bufs(1)
        }
      }

    if tpe != GgmlType.F16 then
      test(s"integer matmul with $tpe weights stays within the quantization error") {
        val t = firstTensor(tpe)
        assume(t.isDefined && cuda.isDefined, s"needs a CUDA device and a local model with $tpe tensors")
        val n      = 7
        val inputs = Seq(randomVector(n * t.get.cols, 16), new Array[Float](n * t.get.rows))
        def op(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
          b.matmul(bufs(0), n)(b.weight(t.get) -> bufs(1))
          bufs(1)
        val expected = run(cpu, inputs, n * t.get.rows)((b, bufs) => op(b)(bufs))
        val actual   = run(cuda.get, inputs, n * t.get.rows)((b, bufs) => op(b)(bufs))
        val err      = relativeError(actual, expected)
        println(f"$tpe integer path: relative error $err%.5f")
        assert(err < 0.02, s"relative error $err")
      }

      test(s"integer matmul with $tpe weights is exact for inputs representable in 8 bits") {
        val t = firstTensor(tpe)
        assume(t.isDefined && cuda.isDefined, s"needs a CUDA device and a local model with $tpe tensors")
        // Integers in [-127, 127] with both extremes in every group of 32 quantize without loss.
        val rng = new scala.util.Random(17)
        val x   = Array.tabulate(t.get.cols)(i => if i % 32 == 0 then 127f else if i % 32 == 1 then -127f else (rng.nextInt(255) - 127).toFloat)
        val inputs = Seq(x, new Array[Float](t.get.rows))
        def op(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
          b.matmul(bufs(0), 1)(b.weight(t.get) -> bufs(1))
          bufs(1)
        val expected = run(cpu, inputs, t.get.rows)((b, bufs) => op(b)(bufs))
        val actual   = run(cuda.get, inputs, t.get.rows)((b, bufs) => op(b)(bufs))
        assert(relativeError(actual, expected) < 1e-4, s"relative error ${relativeError(actual, expected)}")
      }

  test("integer matmul with Q8_0, Q2_0, Q4_0, IQ4_NL and NVFP4 weights: exact for inputs of 8 bits, within the quantization error otherwise") {
    assume(cuda.isDefined, "needs a CUDA device")
    for tpe <- Seq(GgmlType.Q8_0, GgmlType.Q2_0, GgmlType.Q4_0, GgmlType.IQ4_NL, GgmlType.NVFP4); (rows, cols) <- Seq((200, 1024), (37, 192), (16, 3584)); n <- Seq(1, 3, 8) do
      val w   = randomQuantized("w", IArray(rows, cols), tpe, 55)
      val rng = new scala.util.Random(56)
      def product(x: Array[Float], b: Backend): Array[Float] = run(b, Seq(x, new Array[Float](n * rows)), n * rows) { (b, bufs) =>
        b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
        bufs(1)
      }
      val whole = Array.tabulate(n * cols)(i => if i % 32 == 0 then 127f else if i % 32 == 1 then -127f else (rng.nextInt(255) - 127).toFloat)
      assert(relativeError(product(whole, cuda.get), product(whole, cpu)) < 1e-4, s"$rows x $cols, $n rows")
      val any = randomVector(n * cols, 57)
      assert(relativeError(product(any, cuda.get), product(any, cpu)) < 0.02, s"$rows x $cols, $n rows")
      // In float, a few rows at a time and as a batch.
      for m <- Seq(n, 40) do
        compare(Seq(randomVector(m * cols, 58), new Array[Float](m * rows)), m * rows, 1e-4) { b => bufs =>
          b.matmul(bufs(0), m)(b.weight(w) -> bufs(1))
          bufs(1)
        }
  }

  /** The cuBLAS fallback receives independently rounded binary16 inputs and weights, and returns FP32.
    * Decode GGUF on the host and accumulate those operands in Double, including the FP32 residual.
    * The per-output bound scales with the sum of absolute terms even when the dot nearly cancels.
    */
  private final class HostHalfProduct(w: TensorInfo, inputs: Array[Float], n: Int):
    private def half(v: Float): Double = java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(v)).toDouble
    private val weights = scallama.gguf.Dequant.all(w).map(half)
    private val x = inputs.map(half)
    private val dots = new Array[Double](n * w.rows)
    private val norms = new Array[Double](dots.length)
    for i <- dots.indices do
      val xi = (i / w.rows) * w.cols
      val wi = (i % w.rows) * w.cols
      var k = 0
      while k < w.cols do
        val term = x(xi + k) * weights(wi + k)
        dots(i) += term
        norms(i) += Math.abs(term)
        k += 1

    def check(actual: Array[Float], residual: Option[Array[Float]]): Unit =
      assertEquals(actual.length, dots.length)
      // Half times half is exact in FP32 for this finite fixture. Allow one FP32 ulp per
      // accumulation (also covers truncation), the residual addition and the final store.
      val nu = (w.cols + 2) * Math.scalb(1.0, -23)
      val gamma = nu / (1.0 - nu)
      var worst = 0.0
      for i <- dots.indices do
        val bias = residual.fold(0.0)(_(i).toDouble)
        val error = Math.abs(actual(i).toDouble - (dots(i) + bias))
        val norm = norms(i) + Math.abs(bias)
        val scaled = if norm == 0.0 then (if error == 0.0 then 0.0 else Double.PositiveInfinity) else error / norm
        worst = Math.max(worst, scaled)
      assert(worst <= gamma, s"${w.tpe}, ${w.rows} x ${w.cols}, $n inputs, add=${residual.isDefined}: maximum normalized error $worst exceeds $gamma")

  // The tensor-core products use the inputs of the row-wise integer kernels, so the two agree
  // up to the order of summation. Shapes that do not fill a block's tiles are part of the test.
  for
    tpe       <- Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0, GgmlType.Q2_0, GgmlType.Q4_0, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4)
    // Tiles of 32, 64, 96 and 128 inputs, one and several to a batch, batches whose last
    // tile of 128 has one group of 32 inputs or three, and a tile of 32 that is only part
    // filled.
    (rows, n) <- Seq((200, 9), (77, 12), (130, 17), (64, 24), (128, 32), (333, 33), (300, 70), (64, 100), (130, 128), (96, 140), (257, 200), (100, 270))
  do
    test(s"requested tensor-core matmul with $tpe weights agrees with the available product, $rows rows by $n inputs") {
      assume(cuda.isDefined, "needs a CUDA device")
      val cols   = 768
      val w      = randomQuantized("w", IArray(rows, cols), tpe, 51)
      val inputs = Seq(randomVector(n * cols, 52), new Array[Float](n * rows))
      def op(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
        bufs(1)
      // On SM80+ these tiles use the row kernels' 8-bit activations. An older device
      // falls back to the ordinary batch product (cuBLAS FP16 when available).
      val host = Option.when(!hasIntegerTiles && hasBlas)(new HostHalfProduct(w, inputs(0), n))
      val reference = if hasIntegerTiles then scallama.cuda.CudaBackend(gemmMinBatch = Int.MaxValue, tiledMaxRows = Some(0))
                      else scallama.cuda.CudaBackend(productsBy = Some("float16"))
      // In the smaller tiles, and where a format has them in the larger ones.
      val tiled   = Seq(Int.MaxValue, 0).map(from => scallama.cuda.CudaBackend(tiledMaxRows = Some(512), largerTilesFrom = Some(from)))
      try
        val expected = run(reference, inputs, n * rows)((b, bufs) => op(b)(bufs))
        for backend <- tiled do
          val actual = run(backend, inputs, n * rows)((b, bufs) => op(b)(bufs))
          host.foreach(_.check(actual, None))
          assert(relativeError(actual, expected) < 1e-5, s"relative error ${relativeError(actual, expected)}")
        // And added to what is there, as the product that ends a sub-block is.
        val stream = Seq(inputs(0), randomVector(n * rows, 53), new Array[Float](n * rows))
        def adding(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
          b.matmulAdding(bufs(0), n)(b.weight(w), rows, bufs(1), bufs(2))
          bufs(1)
        val summed = run(reference, stream, n * rows)((b, bufs) => adding(b)(bufs))
        for backend <- tiled do
          val actual = run(backend, stream, n * rows)((b, bufs) => adding(b)(bufs))
          host.foreach(_.check(actual, Some(stream(1))))
          assert(relativeError(actual, summed) < 1e-5, s"relative error ${relativeError(actual, summed)} when adding")
      finally
        reference.close()
        tiled.foreach(_.close())
    }

  // The row-wise integer kernels give a weight row to one warp or to several, which take its
  // blocks in turn. However many there are, the sums are the same up to their order: with
  // fewer warps than take the row in one step, with exactly as many, and with more than it
  // has work for; for rows that do not fill the last block of the grid; adding or not.
  for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0, GgmlType.Q2_0, GgmlType.Q4_0, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4) do
    test(s"row-wise integer matmul with $tpe weights is the same however many warps share a row") {
      assume(cuda.isDefined, "needs a CUDA device")
      val (rows, cols) = (203, 2816)
      val w            = randomQuantized("w", IArray(rows, cols), tpe, 61)
      def product(n: Int)(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
        bufs(1)
      def adding(n: Int)(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.matmulAdding(bufs(0), n)(b.weight(w), rows, bufs(1), bufs(2))
        bufs(1)
      def inputs(n: Int) = Seq(randomVector(n * cols, 62), randomVector(n * rows, 63), new Array[Float](n * rows))
      val alone  = scallama.cuda.CudaBackend(rowWarps = Some(1))
      val shared = Seq(2, 3, 6, 16).map(warps => warps -> scallama.cuda.CudaBackend(rowWarps = Some(warps)))
      try
        for n <- Seq(1, 3, 8) do
          val expected = run(alone, inputs(n), n * rows)((b, bufs) => product(n)(b)(bufs))
          val summed   = run(alone, inputs(n), n * rows)((b, bufs) => adding(n)(b)(bufs))
          for (warps, backend) <- shared do
            val actual = run(backend, inputs(n), n * rows)((b, bufs) => product(n)(b)(bufs))
            assert(relativeError(actual, expected) < 1e-5, s"relative error ${relativeError(actual, expected)} with $warps warps on a row, $n inputs")
            val added = run(backend, inputs(n), n * rows)((b, bufs) => adding(n)(b)(bufs))
            assert(relativeError(added, summed) < 1e-5, s"relative error ${relativeError(added, summed)} with $warps warps on a row, $n inputs, adding")
      finally
        alone.close()
        shared.foreach(_(1).close())
    }

  // From a few input rows on the same products go to the tensor cores, sixteen weight rows to
  // a tile that one warp or several take. The sums are those of a warp to a row up to their
  // order: for every number of input rows up to eight, for more in one, two and four tiles
  // of eight inputs that are full or not, and for a batch of more than a launch takes; with
  // one, two, four and eight warps on a tile (as many as the rows have blocks of 256
  // columns), for rows that do not fill the last tile or the last block of the grid, for a
  // matrix of fewer rows than a tile; adding or not. (Both backends multiply every batch
  // row-wise here: the one in passes of eight rows, the other in tiles.)
  private val fewAndMore = (1 to 8) ++ Seq(9, 12, 16, 17, 24, 31, 32, 40)

  for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4) do
    test(s"a few rows with $tpe weights are the same on the tensor cores as with a warp to a row") {
      assume(cuda.isDefined, "needs a CUDA device")
      val rowWise = scallama.cuda.CudaBackend(gemmMinBatch = Int.MaxValue, tiledMaxRows = Some(0), rowWarps = Some(1))
      val tiles   = scallama.cuda.CudaBackend(gemmMinBatch = Int.MaxValue, tiledMaxRows = Some(0), rowTiles = Some(1))
      try
        for ((rows, cols), shape) <- Seq((203, 2816), (16, 256), (7, 512), (130, 1024)).zipWithIndex; n <- fewAndMore do
          val w      = randomQuantized("w", IArray(rows, cols), tpe, 81 + shape)
          val inputs = Seq(randomVector(n * cols, 85 + n), randomVector(n * rows, 86), new Array[Float](n * rows))
          def product(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
            b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
            bufs(1)
          def adding(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
            b.matmulAdding(bufs(0), n)(b.weight(w), rows, bufs(1), bufs(2))
            bufs(1)
          val expected = run(rowWise, inputs, n * rows)((b, bufs) => product(b)(bufs))
          val actual   = run(tiles, inputs, n * rows)((b, bufs) => product(b)(bufs))
          assert(relativeError(actual, expected) < 1e-5, s"relative error ${relativeError(actual, expected)}, $rows x $cols, $n inputs")
          val summed = run(rowWise, inputs, n * rows)((b, bufs) => adding(b)(bufs))
          val added  = run(tiles, inputs, n * rows)((b, bufs) => adding(b)(bufs))
          assert(relativeError(added, summed) < 1e-5, s"relative error ${relativeError(added, summed)}, $rows x $cols, $n inputs, adding")
        // Three matrices of one input in one launch: each is what it is by itself.
        for n <- Seq(5, 13, 27) do
          joined(tiles, tpe, n)
      finally
        rowWise.close()
        tiles.close()
    }

  /** Three matrices with one input of `n` rows in one launch of the tiles: each is what it is by itself. */
  private def joined(tiles: Backend, tpe: GgmlType, n: Int): Unit =
    val cols      = 1024
    val shapes    = Seq(203, 7, 130)
    val weights   = shapes.zipWithIndex.map((rows, i) => randomQuantized(s"w$i", IArray(rows, cols), tpe, 87 + i))
    val x         = randomVector(n * cols, 88)
    val apart     = weights.zip(shapes).map { (w, rows) =>
      run(tiles, Seq(x, new Array[Float](n * rows)), n * rows) { (b, bufs) =>
        b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
        bufs(1)
      }
    }
    for ((rows, expected), i) <- shapes.zip(apart).zipWithIndex do
      val actual = run(tiles, x +: shapes.map(rows => new Array[Float](n * rows)), n * rows) { (b, bufs) =>
        b.matmul(bufs(0), n)(weights.zipWithIndex.map((w, k) => b.weight(w) -> bufs(k + 1))*)
        bufs(i + 1)
      }
      assertEquals(actual.toSeq, expected.toSeq, s"product $i of three in one launch, $n inputs")

  // Float16 weights with a few rows go there too, with the rows as float16: what that loses
  // is what a batch loses on its way through cuBLAS. Alone, and beside a quantized matrix of
  // the same input, which takes the rows in 8-bit form.
  test("a few rows with float16 weights on the tensor cores agree with a warp to a row") {
    assume(cuda.isDefined, "needs a CUDA device")
    val rowWise = scallama.cuda.CudaBackend(gemmMinBatch = Int.MaxValue, tiledMaxRows = Some(0), rowWarps = Some(1))
    val tiles   = scallama.cuda.CudaBackend(gemmMinBatch = Int.MaxValue, tiledMaxRows = Some(0), rowTiles = Some(1))
    try
      for ((rows, cols), shape) <- Seq((203, 2816), (7, 96), (130, 1024)).zipWithIndex; n <- fewAndMore do
        val w      = f16Tensor("w", rows, cols, randomVector(rows * cols, 91 + shape, 0.05f))
        val inputs = Seq(randomVector(n * cols, 95 + n), new Array[Float](n * rows))
        def product(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
          b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
          bufs(1)
        val expected = run(rowWise, inputs, n * rows)((b, bufs) => product(b)(bufs))
        val actual   = run(tiles, inputs, n * rows)((b, bufs) => product(b)(bufs))
        assert(relativeError(actual, expected) < 2e-3, s"relative error ${relativeError(actual, expected)}, $rows x $cols, $n inputs")
      val (rows, cols, n) = (130, 1024, 6)
      val half      = f16Tensor("half", rows, cols, randomVector(rows * cols, 97, 0.05f))
      val quantized = randomQuantized("quantized", IArray(rows, cols), GgmlType.Q4_K, 98)
      val inputs    = Seq(randomVector(n * cols, 99), new Array[Float](n * rows), new Array[Float](n * rows))
      for which <- 1 to 2 do
        def both(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
          b.matmul(bufs(0), n)(b.weight(half) -> bufs(1), b.weight(quantized) -> bufs(2))
          bufs(which)
        val expected = run(rowWise, inputs, n * rows)((b, bufs) => both(b)(bufs))
        val actual   = run(tiles, inputs, n * rows)((b, bufs) => both(b)(bufs))
        assert(relativeError(actual, expected) < 2e-3, s"relative error ${relativeError(actual, expected)} of product $which of two")
    finally
      rowWise.close()
      tiles.close()
  }

  // Products of one input go in one launch where their formats agree, three at a time: the
  // blocks of the grid are shared out among the matrices, whose rows differ and do not fill
  // their last blocks. Four of one format and one of another make a launch of three, one of
  // one, and one of the other format; each must be what it is when multiplied by itself.
  for (warps, n) <- Seq((1, 1), (1, 5), (4, 1), (4, 3)) do
    test(s"row-wise integer products of one input are the same in one launch as apart, $warps warps on a row, $n inputs") {
      assume(cuda.isDefined, "needs a CUDA device")
      val cols     = 1024
      val shapes   = Seq((203, GgmlType.Q4_K), (77, GgmlType.Q4_K), (64, GgmlType.Q6_K), (130, GgmlType.Q4_K), (9, GgmlType.Q4_K))
      val weights  = shapes.zipWithIndex.map { case ((rows, tpe), i) => randomQuantized(s"w$i", IArray(rows, cols), tpe, 70 + i) }
      val x        = randomVector(n * cols, 69)
      val backend  = scallama.cuda.CudaBackend(rowWarps = Some(warps))
      try
        val apart = weights.zip(shapes).map { case (w, (rows, _)) =>
          run(backend, Seq(x, new Array[Float](n * rows)), n * rows) { (b, bufs) =>
            b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
            bufs(1)
          }
        }
        val together = x +: shapes.map((rows, _) => new Array[Float](n * rows))
        for (((rows, _), expected), i) <- shapes.zip(apart).zipWithIndex do
          val actual = run(backend, together, n * rows) { (b, bufs) =>
            b.matmul(bufs(0), n)(weights.zipWithIndex.map((w, k) => b.weight(w) -> bufs(k + 1))*)
            bufs(i + 1)
          }
          assertEquals(actual.toSeq, expected.toSeq, s"product $i of five")
      finally backend.close()
    }

  // The largest few of a row are found on the device and only they come back. They must be
  // the ones the host finds in the whole row, in its order: rows as wide as a vocabulary and
  // rows that do not fill their last chunk, one and several, values that occur twice (the
  // earlier first), and the largest of all at the very end of a row.
  // (Rows of fewer chunks than values wanted are read whole: the last three.)
  for (n, width, k) <- Seq((1, 151936, 20), (3, 151936, 1), (32, 20000, 64), (1, 262144, 40), (2, 5000, 64), (1, 300, 5), (32, 2000, 20)) do
    test(s"the $k largest of $n rows of $width values, found on the device, are those the host finds") {
      assume(cuda.isDefined, "needs a CUDA device")
      val values = randomVector(n * width, 80 + k, scale = 4f)
      for row <- 0 until n do
        val at = row * width
        val largest = scallama.argMax(width)(i => values(at + i))
        values(at + (largest + width / 2) % width) = values(at + largest) // the largest, twice
        values(at + width - 1) = values(at + largest) + (if row % 2 == 0 then 1f else -0.5f)
        values(at + 7) = values(at + 3)
      for b <- Seq[Backend](gpuDefault, gpu) do
        val buf = b.alloc(n * width)
        b.write(buf, values, n * width)
        val found    = b.top(buf, n, width, k)
        val expected = (0 until n).map(row => scallama.Top.of(values.slice(row * width, (row + 1) * width), k))
        for row <- 0 until n do
          assertEquals(found(row).indices.toSeq, expected(row).indices.toSeq, s"row $row of ${b.name}")
          assertEquals(found(row).values.toSeq, expected(row).values.toSeq, s"row $row of ${b.name}")
    }

  test("a row with more values at the threshold than the device has room for is read whole") {
    assume(cuda.isDefined, "needs a CUDA device")
    val (n, width, k) = (2, 4000, 5)
    val values        = Array.fill(n * width)(1.5f)
    values(width + 17) = 2f // the second row has one that stands out
    val buf = gpuDefault.alloc(n * width)
    gpuDefault.write(buf, values, n * width)
    val found = gpuDefault.top(buf, n, width, k)
    assertEquals(found(0).indices.toSeq, Seq(0, 1, 2, 3, 4))
    assertEquals(found(1).indices.toSeq, Seq(17, 0, 1, 2, 3))
    assertEquals(found(1).values.toSeq, Seq(2f, 1.5f, 1.5f, 1.5f, 1.5f))
  }

  // Passes that come again and again with everything moving in step are given to the device
  // ahead of the host's walk. What they compute must be what the walk asks for, whether the
  // device was ahead and right, ahead and wrong (the step breaks: the pass is run again), or
  // not ahead at all (the sequence did not move on by one).
  test("passes the device is given ahead compute what the host asks for, also when it asks for something else") {
    assume(cuda.isDefined, "needs a CUDA device")
    val (dim, rows) = (1024, 64)
    val table       = randomVector(rows * dim, 90)
    // Pass number i reads a row of the table: the next one each time, but for two breaks.
    val row = IArray(0, 1, 2, 3, 4, 5, 6, 7, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49)
    // Where the sequence is said to stand: one further each time, but once not.
    val at = IArray(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16)
    // What a caller leaves for the time the device works is done once a pass, whatever became of the pass.
    val meanwhile = java.util.concurrent.atomic.AtomicInteger()
    def passes(b: Backend): Seq[Seq[Float]] =
      val (source, aside, work) = (b.alloc(rows * dim), b.alloc(dim), b.alloc(dim))
      val cache                 = b.kvCache(32, Seq(dim))
      b.write(source, table, rows * dim)
      row.indices.map { i =>
        b.launchEarly("a row a pass", Seq((cache, at(i))), () => meanwhile.incrementAndGet(): Unit) {
          b.write(work, randomVector(dim, 91 + i), dim)
          b.copy(source, row(i) * dim, aside, 0, dim)
          b.add(work, aside, dim)
          b.scale(work, 0.5f, dim)
          b.add(work, aside, dim)
          val out = new Array[Float](dim)
          b.read(work, 0, out)
          out.toSeq
        }
      }
    val expected = passes(cpu)
    val ahead    = scallama.cuda.CudaBackend()
    val walked   = scallama.cuda.CudaBackend(foresight = false)
    try
      assertEquals(passes(walked), expected)
      assertEquals(walked.foreseenPasses, Some(EarlyLaunches(0L, 0L)))
      assertEquals(passes(ahead), expected)
      // Three passes are walked before one is foreseen: five are ahead until the rows break,
      // which is the sixth, missed and walked again. Two more are walked and two are ahead
      // until the sequence stands still; that pass and two more are walked, two are ahead.
      assertEquals(ahead.foreseenPasses, Some(EarlyLaunches(10L, 1L)))
      assertEquals(meanwhile.get, 3 * row.length)
    finally
      ahead.close()
      walked.close()
  }

  // The device is given a pass as soon as what the pass was foreseen to begin with is
  // uploaded. If the host then uploads more before its first launch, the device began
  // without it, and the pass is walked again.
  test("an upload that was not foreseen, after the device was given the pass, has the pass walked again") {
    assume(cuda.isDefined, "needs a CUDA device")
    val dim = 1024
    def passes(b: Backend): Seq[Seq[Float]] =
      val (work, beside) = (b.alloc(dim), b.alloc(dim))
      val cache          = b.kvCache(32, Seq(dim))
      b.write(beside, randomVector(dim, 201), dim)
      (0 until 10).map { i =>
        b.launchEarly("with one upload more, once", Seq((cache, i)), () => ()) {
          b.write(work, randomVector(dim, 210 + i), dim)
          if i == 6 then b.write(beside, randomVector(dim, 202), dim)
          b.add(work, beside, dim)
          b.scale(work, 0.5f, dim)
          val out = new Array[Float](dim)
          b.read(work, 0, out)
          out.toSeq
        }
      }
    val ahead = scallama.cuda.CudaBackend()
    try
      assertEquals(passes(ahead), passes(cpu))
      // Three are walked, then four are ahead, of which the seventh, with its second upload, is missed.
      assertEquals(ahead.foreseenPasses, Some(EarlyLaunches(4L, 1L)))
    finally ahead.close()
  }

  // A pass given ahead writes where the steps of its arguments lead. When the host then
  // writes somewhere else, walking the pass again does not take back what the device wrote.
  test("a pass given ahead leaves a row no pass asked for as it was") {
    assume(cuda.isDefined, "needs a CUDA device")
    val (dim, rows) = (1024, 4)
    val input       = randomVector(dim, 301)
    val ahead       = scallama.cuda.CudaBackend()
    try
      val (work, out) = (ahead.alloc(dim), ahead.alloc(rows * dim))
      val cache       = ahead.kvCache(32, Seq(dim))
      ahead.write(out, new Array[Float](rows * dim), rows * dim)
      // Rows 0, 1 and 2 in step, then row 0 again where row 3 would come next.
      for (target, at) <- Seq(0, 1, 2, 0).zipWithIndex do
        ahead.launchEarly("a row the caller chooses", Seq((cache, at)), () => ()) {
          ahead.write(work, input, dim)
          ahead.copy(work, 0, out, target * dim, dim)
          ahead.read(out, target * dim, new Array[Float](dim))
        }
      val last = new Array[Float](dim)
      ahead.read(out, (rows - 1) * dim, last)
      assertEquals(last.toSeq, Seq.fill(dim)(0f), "a row that only the foreseen pass wrote")
    finally ahead.close()
  }

  // Steps of several sequences together: attention reads where each stands from a table,
  // which is uploaded before the pass so that the pass is launches alone.
  private def checkThreeSlotReplay(lengths: Seq[Int], steps: Int, attentionBy: Option[String] = None)(checkCounts: IndexedSeq[(Long, Long)] => Unit): Unit =
    assume(cuda.isDefined, "needs a CUDA device")
    import scallama.cuda.RowReplayFixture.{headDim, heads, kvHeads, positions}
    val width       = kvHeads * headDim
    val n           = lengths.length
    val frequencies = Array.tabulate(headDim / 2)(i => Math.pow(10000.0, -2.0 * i / headDim))
    def passes(b: Backend, after: () => Unit = () => ()): Seq[Seq[Float]] =
      val caches = lengths.zipWithIndex.map { (length, i) =>
        val cache  = b.kvCache(positions, Seq(width))
        val (k, v) = (b.alloc(length * width), b.alloc(length * width))
        b.write(k, randomVector(length * width, 120 + 2 * i), length * width)
        b.write(v, randomVector(length * width, 121 + 2 * i), length * width)
        b.kvStore(cache, 0, Span(0, length, 0), k, v)
        cache
      }
      val (q, k, v, out) = (b.alloc(n * heads * headDim), b.alloc(n * width), b.alloc(n * width), b.alloc(n * heads * headDim))
      (0 until steps).map { step =>
        val at = lengths.map(_ + step)
        val value = b.launchEarly("steps of three", caches.zip(at), () => ()) {
          b.write(q, randomVector(n * heads * headDim, 130 + step), n * heads * headDim)
          b.write(k, randomVector(n * width, 150 + step), n * width)
          b.write(v, randomVector(n * width, 170 + step), n * width)
          val sequences = caches.indices.map(i => b.Sequence(caches(i), Span(i, 1, at(i)), None))
          b.attend(q, k, v, out, 0, sequences, heads, kvHeads, headDim, frequencies, RopePairing.SplitHalf, None, None, None, 1e-6f, 0.09f, Int.MaxValue)
          val result = new Array[Float](n * heads * headDim)
          b.read(out, 0, result)
          result.toSeq
        }
        after()
        value
      }
    val expected = passes(cpu)
    val ahead    = scallama.cuda.CudaBackend(attentionBy = attentionBy)
    val walked   = scallama.cuda.CudaBackend(foresight = false, attentionBy = attentionBy)
    try
      val counts = Vector.newBuilder[(Long, Long)]
      val early = passes(ahead, () => ahead.foreseenPasses.foreach(seen => counts += ((seen.launched, seen.repeated))))
      val plain = passes(walked)
      assertEquals(early, plain)
      for (step, right) <- early.zip(expected) do assert(relativeError(step.toArray, right.toArray) < 2e-3)
      checkCounts(counts.result())
    finally
      ahead.close()
      walked.close()

  test("steps of several sequences together are given to the device ahead") {
    checkThreeSlotReplay(Seq(3, 40, 80), 9) { counts =>
      // The first step allocates scratch, then three walks establish the program.
      assertEquals(counts.last, (5L, 0L))
    }
  }

  test("two rows of one dense cache in a pass are stored and read one after the other") {
    assume(cuda.isDefined, "needs a CUDA device")
    // Backend.attend is defined sequence by sequence: the second row overwrites position 0
    // only after the first row has read it.
    val (heads, kvHeads, headDim) = (8, 2, 128)
    val width       = kvHeads * headDim
    val frequencies = Array.tabulate(headDim / 2)(i => Math.pow(10000.0, -2.0 * i / headDim))
    def run(b: Backend): Array[Float] =
      val cache          = b.kvCache(256, Seq(width))
      val (q, k, v, out) = (b.alloc(2 * heads * headDim), b.alloc(2 * width), b.alloc(2 * width), b.alloc(2 * heads * headDim))
      b.write(q, randomVector(2 * heads * headDim, 401), 2 * heads * headDim)
      b.write(k, randomVector(2 * width, 402), 2 * width)
      b.write(v, randomVector(2 * width, 403), 2 * width)
      val sequences = Seq(0, 1).map(i => b.Sequence(cache, Span(i, 1, 0), None))
      b.attend(q, k, v, out, 0, sequences, heads, kvHeads, headDim, frequencies, RopePairing.SplitHalf, None, None, None, 1e-6f, 0.09f, 1)
      val result = new Array[Float](2 * heads * headDim)
      b.read(out, 0, result)
      result
    val (want, got) = (run(cpu), run(cuda.get))
    for row <- 0 until 2 do
      val (from, until) = (row * heads * headDim, (row + 1) * heads * headDim)
      val error         = relativeError(got.slice(from, until), want.slice(from, until))
      assert(error < 2e-3, clues(row, error))
  }

  test("a causal span with a text end sees the same keys on the processor and the device") {
    assume(cuda.isDefined, "needs a CUDA device")
    // Span.untilKey puts the text end first; the device's routes and mask put `causal` first.
    val (heads, kvHeads, headDim, filled) = (2, 1, 64, 65)
    def run(b: Backend)(span: Span): Array[Float] =
      val cache  = b.kvCache(128, Seq(kvHeads * headDim))
      val (k, v) = (b.alloc(filled * headDim), b.alloc(filled * headDim))
      b.write(k, new Array[Float](filled * headDim), filled * headDim)
      b.write(v, Array.tabulate(filled * headDim)(i => if i / headDim == filled - 1 then 1f else 0f), filled * headDim)
      b.kvStore(cache, 0, Span(0, filled, 0), k, v)
      val (q, out) = (b.alloc(heads * headDim), b.alloc(heads * headDim))
      b.write(q, new Array[Float](heads * headDim), heads * headDim)
      b.attention(q, cache, 0, span, heads, kvHeads, headDim, 0.125f, Int.MaxValue, out)
      val result = new Array[Float](heads * headDim)
      b.read(out, 0, result)
      result
    // Refusing the combination, at construction or on both backends alike, settles it too.
    val outcomes = Seq[Backend](cpu, cuda.get).map(b => scala.util.Try(Span(0, 1, filled - 2, textEnd = Some(filled))).map(run(b)))
    (outcomes(0).toOption, outcomes(1).toOption) match
      case (Some(want), Some(got)) => assert(relativeError(got, want) < 1e-3, clues(want.take(2).toSeq, got.take(2).toSeq))
      case (want, got)             => assertEquals(want.isDefined, got.isDefined, "one backend refused what the other took")
  }

  test("a masked later value that narrows to infinity leaves an earlier row's answer finite") {
    assume(cuda.isDefined, "needs a CUDA device")
    val (heads, kvHeads, headDim) = (2, 1, 128)
    scala.util.Using.resource(scallama.cuda.CudaBackend(attentionBy = Some("kernel"))) { b =>
      val cache          = b.kvCache(64, Seq(kvHeads * headDim))
      val (q, k, v, out) = (b.alloc(2 * heads * headDim), b.alloc(2 * headDim), b.alloc(2 * headDim), b.alloc(2 * heads * headDim))
      b.write(q, randomVector(2 * heads * headDim, 501), 2 * heads * headDim)
      b.write(k, randomVector(2 * headDim, 502), 2 * headDim)
      // Row 0's value is one in every component; row 1's first component is beyond float16.
      b.write(v, Array.tabulate(2 * headDim)(i => if i < headDim then 1f else if i == headDim then 70000f else 0f), 2 * headDim)
      // kvStore saturates to 65504 (to_half); the pass's own store (head_vector's put) narrows to infinity.
      val frequencies = Array.fill(headDim / 2)(0.0)
      b.attend(q, k, v, out, 0, Seq(b.Sequence(cache, Span(0, 2, 0), None)), heads, kvHeads, headDim, frequencies, RopePairing.SplitHalf, None, None, None, 1e-6f, 0.09f, Int.MaxValue)
      val result = new Array[Float](2 * heads * headDim)
      b.read(out, 0, result)
      val first = result.take(heads * headDim)
      assert(first.forall(x => Math.abs(x - 1f) < 1e-3f), clues(first.take(4).toSeq))
    }
  }

  test("attention forced to products also takes two dense decode rows together by products") {
    assume(cuda.isDefined, "needs a CUDA device")
    val (heads, kvHeads, headDim) = (8, 2, 128)
    val width       = kvHeads * headDim
    val lengths     = Seq(40, 80)
    val frequencies = Array.fill(headDim / 2)(0.0) // no turn: the prepared queries are the written ones
    scala.util.Using.resource(scallama.cuda.CudaBackend(attentionBy = Some("products"))) { b =>
      val caches = lengths.zipWithIndex.map { (length, i) =>
        val cache  = b.kvCache(256, Seq(width))
        val (k, v) = (b.alloc(length * width), b.alloc(length * width))
        b.write(k, randomVector(length * width, 610 + 2 * i), length * width)
        b.write(v, randomVector(length * width, 611 + 2 * i), length * width)
        b.kvStore(cache, 0, Span(0, length, 0), k, v)
        cache
      }
      val (q, k, v) = (b.alloc(2 * heads * headDim), b.alloc(2 * width), b.alloc(2 * width))
      val (together, alone) = (b.alloc(2 * heads * headDim), b.alloc(2 * heads * headDim))
      b.write(q, randomVector(2 * heads * headDim, 620), 2 * heads * headDim)
      b.write(k, randomVector(2 * width, 621), 2 * width)
      b.write(v, randomVector(2 * width, 622), 2 * width)
      val sequences = caches.indices.map(i => b.Sequence(caches(i), Span(i, 1, lengths(i)), None))
      b.attend(q, k, v, together, 0, sequences, heads, kvHeads, headDim, frequencies, RopePairing.SplitHalf, None, None, None, 1e-6f, 0.09f, Int.MaxValue)
      // The same rows one span at a time, which takes products, on the caches as the pass left them.
      for i <- caches.indices do b.attention(q, caches(i), 0, Span(i, 1, lengths(i)), heads, kvHeads, headDim, 0.09f, Int.MaxValue, alone)
      val (got, want) = (new Array[Float](2 * heads * headDim), new Array[Float](2 * heads * headDim))
      b.read(together, 0, got)
      b.read(alone, 0, want)
      assertEquals(got.map(java.lang.Float.floatToRawIntBits).toSeq, want.map(java.lang.Float.floatToRawIntBits).toSeq)
    }
  }

  test("multi-slot attention recovers when the row kernel changes its slice grid") {
    assume(hasCuda, "needs CUDA")
    val shorter = Seq(3, 40)
    val warmup = 6
    val afterCrossing = 7
    val crossing = scala.util.Using.resource(new scallama.cuda.Driver()) { d =>
      scallama.cuda.RowReplayFixture.crossing(d.multiprocessors, shorter.size + 1,
        (shorter.max + warmup + 1) to (scallama.cuda.RowReplayFixture.positions - afterCrossing))
    }
    assume(crossing.isDefined, "the row kernel needs a slice-grid change within these caches")
    val longest = crossing.get - warmup - 1
    checkThreeSlotReplay(shorter :+ longest, warmup + 1 + afterCrossing, Some("rows")) { counts =>
      val before = counts(warmup - 1)
      val after = counts(warmup)
      assert(before._1 > 0L)
      assertEquals(before._2, 0L)
      assertEquals(after, (before._1 + 1L, 1L))
      assertEquals(counts.last._2, 1L)
      assert(counts.last._1 > after._1, "replay resumes with the new grid")
    }
  }

  test("row attention keeps the mass of slices whose largest score is -Float.MaxValue") {
    assume(hasCuda, "needs CUDA")
    // 65 keys need two slices of the row kernel (at most 64 positions each), and a merge.
    // Every score is exactly -Float.MaxValue: q = (-MaxValue, 0, ...), k = (1, 0, ...), scale one.
    val (headDim, filled) = (64, 65)
    scala.util.Using.resource(scallama.cuda.CudaBackend(attentionBy = Some("rows"))) { b =>
      val cache  = b.kvCache(128, Seq(headDim))
      val (k, v) = (b.alloc(filled * headDim), b.alloc(filled * headDim))
      b.write(k, Array.tabulate(filled * headDim)(i => if i % headDim == 0 then 1f else 0f), filled * headDim)
      b.write(v, Array.fill(filled * headDim)(1f), filled * headDim)
      b.kvStore(cache, 0, Span(0, filled, 0), k, v)
      val (q, out) = (b.alloc(headDim), b.alloc(headDim))
      b.write(q, Array.tabulate(headDim)(i => if i == 0 then -Float.MaxValue else 0f), headDim)
      b.attention(q, cache, 0, Span(0, 1, filled - 1), 1, 1, headDim, 1f, Int.MaxValue, out)
      val result = new Array[Float](headDim)
      b.read(out, 0, result)
      // Equal scores weigh every value alike: the mean of ones is one.
      assert(result.forall(x => Math.abs(x - 1f) < 1e-3f), clues(result.take(4).toSeq))
    }
  }

  test("a noncausal span whose text end is the view's first position does not read causally") {
    assume(cuda.isDefined, "needs a CUDA device")
    // maskEnd is zero both for causal and for a text end at the origin; the device must not
    // take the second for the first and read key 0 up to the query's own position.
    val (heads, kvHeads, headDim) = (2, 1, 64)
    val b      = cuda.get
    val cache  = b.kvCache(64, Seq(kvHeads * headDim))
    val (k, v) = (b.alloc(headDim), b.alloc(headDim))
    b.write(k, new Array[Float](headDim), headDim)
    b.write(v, Array.fill(headDim)(1f), headDim)
    b.kvStore(cache, 0, Span(0, 1, 0), k, v)
    val (q, out) = (b.alloc(heads * headDim), b.alloc(heads * headDim))
    b.write(q, new Array[Float](heads * headDim), heads * headDim)
    // Refusing the span, at construction or by the backend, settles it too.
    val outcome = scala.util.Try {
      b.attention(q, cache, 0, Span(0, 1, 0, causal = false, textEnd = Some(0)), heads, kvHeads, headDim, 0.125f, Int.MaxValue, out)
      val result = new Array[Float](heads * headDim)
      b.read(out, 0, result)
      result
    }
    for result <- outcome do
      assert(!result.forall(x => Math.abs(x - 1f) < 1e-3f), "the device read key 0, which lies at or past the text end")
  }

  for format <- Seq(GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q5_K); n <- batchSizes do
    test(s"exact matmul with $format weights agrees with host decoding, batch of $n") {
      val (rows, cols) = (19, 768)
      scala.util.Using.resource(java.lang.foreign.Arena.ofConfined()) { host =>
        val w = ExpertFixture.quantized("weights", IArray(rows, cols), format, 21, host)
        compare(Seq(randomVector(n * cols, 22), new Array[Float](n * rows)), n * rows, 1e-4) { b => bufs =>
          b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
          bufs(1)
        }
      }
    }

  /** A float16 matrix of `values`. */
  private def f16Tensor(name: String, rows: Int, cols: Int, values: Array[Float]): TensorInfo =
    val seg = java.lang.foreign.Arena.global().allocate(values.length * 2L, 64)
    for (value, i) <- values.zipWithIndex do seg.set(java.lang.foreign.ValueLayout.JAVA_SHORT, i * 2L, java.lang.Float.floatToFloat16(value))
    TensorInfo(name, IArray(rows, cols), GgmlType.F16, seg)

  /** Random blocks of a K-quantized format with scales in a sensible range. */
  private def randomQuantized(name: String, shape: IArray[Int], tpe: GgmlType, seed: Long): TensorInfo =
    val rng    = new scala.util.Random(seed)
    val blocks = shape.product / tpe.blockElems
    val bytes  = new Array[Byte](blocks * tpe.blockBytes)
    rng.nextBytes(bytes)
    def half(at: Int, value: Float): Unit =
      val h = java.lang.Float.floatToFloat16(value)
      bytes(at) = (h & 0xff).toByte
      bytes(at + 1) = (h >> 8).toByte
    for block <- 0 until blocks do
      val base = block * tpe.blockBytes
      tpe match
        case GgmlType.Q4_K =>
          half(base, 0.001f + rng.nextFloat() * 0.001f)
          half(base + 2, 0.005f + rng.nextFloat() * 0.005f)
        case GgmlType.Q6_K => half(base + 208, 0.0002f + rng.nextFloat() * 0.0002f)
        case GgmlType.Q8_0 => half(base, 0.0005f + rng.nextFloat() * 0.0005f)
        case GgmlType.Q2_0 => half(base, 0.02f + rng.nextFloat() * 0.02f)
        case GgmlType.Q4_0 => half(base, 0.004f + rng.nextFloat() * 0.004f)
        case GgmlType.IQ4_NL | GgmlType.IQ4_XS => half(base, 0.0005f + rng.nextFloat() * 0.0005f)
        case GgmlType.NVFP4 => for i <- 0 until 4 do bytes(base + i) = (0x20 + rng.nextInt(0x38)).toByte
        case other         => fail(s"no generator for $other")
    val seg = java.lang.foreign.Arena.global().allocate(bytes.length, 64)
    seg.copyFrom(java.lang.foreign.MemorySegment.ofArray(bytes))
    TensorInfo(name, shape, tpe, seg, Option.when(tpe == GgmlType.NVFP4)(IArray(0.003f)))

  test("exact Q4_K and Q6_K products preserve every bit at both edges of the row tile") {
    val device = gpu
    val width = 5 * 256 // a final partial warp of quant blocks in both formats
    val inputs = Vector.tabulate(9)(i => randomVector(width, 231 + i, 0.4f))
    val x = device.alloc(inputs.size * width)
    for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K); outputs <- Seq(3, 4, 5, 17) do
      val w = device.weight(randomQuantized("edge", IArray(outputs, width), tpe, 512 + outputs))
      val out = device.alloc(inputs.size * outputs + 1)
      def bits(batch: Seq[Array[Float]]): Vector[Int] =
        val count = batch.size * outputs
        val values = Array.fill(count + 1)(Float.NaN)
        device.write(out, values, values.length)
        device.write(x, batch.flatten.toArray, batch.size * width)
        device.matmul(x, batch.size)(w -> out)
        device.read(out, 0, values)
        assert(values.last.isNaN && values.take(count).forall(_.isFinite))
        values.iterator.take(count).map(java.lang.Float.floatToRawIntBits).toVector
      val reference = inputs.map(row => bits(Seq(row)))
      for n <- Seq(2, 3, 8, 9) do
        assertEquals(bits(inputs.take(n)), reference.take(n).flatten, s"$tpe with $outputs outputs and $n inputs")
  }

  private def f32Experts(name: String, shape: IArray[Int], seed: Long): TensorInfo =
    f32Tensor(name, shape(0) * shape(1), shape(2), randomVector(shape.product, seed, 0.05f)).copy(shape = shape)

  test("G20-018 CPU expert routing rejects a missing score") {
    val tensor = f32Tensor("experts", 2, 1, Array(1f, 2f)).copy(shape = IArray(2, 1, 1))
    val experts = cpu.experts(tensor, tensor, tensor, 1)
    val router = cpu.weight(f32Tensor("router", 1, 1, Array(-1f)))
    val out = Array(0f)
    try
      cpu.expertFfn(Array(1f), 1, router, experts, 1, Activation.Linear, out)
      fail(s"short router was accepted and produced ${out.head}")
    catch case _: IllegalArgumentException => ()
  }

  // Experts: one row per group, several rows per group, and batches that go through cuBLAS.
  for
    quantized <- Seq(false, true)
    n         <- Seq(1, 3, 8, 16, 40)
  do
    test(s"mixture of experts with ${if quantized then "quantized" else "F32"} experts, $n rows") {
      val (count, used, hidden, dim) = (24, 4, 256, 512)
      val (gateShape, downShape)     = (IArray(count, hidden, dim), IArray(count, dim, hidden))
      val (gate, up, down) =
        if quantized then
          (randomQuantized("gate", gateShape, GgmlType.Q4_K, 31), randomQuantized("up", gateShape, GgmlType.Q4_K, 32), randomQuantized("down", downShape, GgmlType.Q6_K, 33))
        else (f32Experts("gate", gateShape, 31), f32Experts("up", gateShape, 32), f32Experts("down", downShape, 33))
      val router = f32Tensor("router", count, dim, randomVector(count * dim, 34))
      val inputs = Seq(randomVector(n * dim, 35 + n), new Array[Float](n * dim))
      def op(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.expertFfn(bufs(0), n, b.weight(router), b.experts(gate, up, down), used, Activation.Silu, bufs(1))
        bufs(1)
      compare(inputs, n * dim, 1e-4)(b => op(b))
      // The engine's path: integer products for a few rows.
      compare(inputs, n * dim, if quantized && n <= 8 then 0.05 else 1e-2, gpuDefault)(b => op(b))
      // The model has the result written over the rows it was computed from.
      def over(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.expertFfn(bufs(0), n, b.weight(router), b.experts(gate, up, down), used, Activation.Silu, bufs(0))
        bufs(0)
      assertEquals(run(cpu, inputs, n * dim)((b, bufs) => over(b)(bufs)).toSeq, run(cpu, inputs, n * dim)((b, bufs) => op(b)(bufs)).toSeq)
      compare(inputs, n * dim, 1e-4)(b => over(b))
    }

  test("experts that do not all fit the device cache replace each other") {
    assume(cuda.isDefined, "no CUDA device")
    val (count, used, hidden, dim) = (96, 8, 256, 256)
    val gate   = randomQuantized("gate", IArray(count, hidden, dim), GgmlType.Q4_K, 41)
    val up     = randomQuantized("up", IArray(count, hidden, dim), GgmlType.Q4_K, 42)
    val down   = randomQuantized("down", IArray(count, dim, hidden), GgmlType.Q4_K, 43)
    val router = f32Tensor("router", count, dim, randomVector(count * dim, 44))
    // Room for 70 of the 96 experts.
    val small  = scallama.cuda.CudaBackend(exact = true, expertCacheBytes = Some(70L * 3 * hidden * dim / 256 * GgmlType.Q4_K.blockBytes))
    try
      val reference = (cpu.weight(router), cpu.experts(gate, up, down))
      val device    = (small.weight(router), small.experts(gate, up, down))
      for (n, round) <- Seq(8, 8, 1, 40, 5, 8, 24, 1, 8).zipWithIndex do
        val inputs = Seq(randomVector(n * dim, 50 + round), new Array[Float](n * dim))
        val expected = run(cpu, inputs, n * dim) { (b, bufs) =>
          b.expertFfn(bufs(0), n, reference(0).asInstanceOf[b.Weight], reference(1).asInstanceOf[b.Experts], used, Activation.Silu, bufs(1))
          bufs(1)
        }
        val actual = run(small, inputs, n * dim) { (b, bufs) =>
          b.expertFfn(bufs(0), n, device(0).asInstanceOf[b.Weight], device(1).asInstanceOf[b.Experts], used, Activation.Silu, bufs(1))
          bufs(1)
        }
        val err = relativeError(actual, expected)
        assert(err < 1e-4, s"round $round with $n rows: relative error $err")
      val use = small.expertCache.get
      assert(use.found > 0 && use.loaded > 70 && use.staged > 0, s"expected reuse, replacement and staging, got $use")
      assertEquals(use.cachedBytes * 96, use.totalBytes * 70)
    finally small.close()
  }

  // The steps of a layer that the GPU does in one launch, against what they are made of.

  test("weights in a format without kernels are multiplied as what they are rewritten to") {
    val (rows, cols, n) = (24, 256, 3)
    for tpe <- Seq(GgmlType.Q4_0, GgmlType.Q5_0, GgmlType.Q2_0, GgmlType.Q1_0, GgmlType.BF16) do
      val bytes = new Array[Byte](Math.toIntExact(tpe.byteSize(rows.toLong * cols)))
      new scala.util.Random(71).nextBytes(bytes)
      // A scale of a sensible size at the head of every block, in place of random bits.
      if tpe.blockElems > 1 then
        for block <- 0 until bytes.length / tpe.blockBytes do
          val scale = java.lang.Float.floatToFloat16(0.01f + block * 1e-4f)
          bytes(block * tpe.blockBytes) = scale.toByte
          bytes(block * tpe.blockBytes + 1) = (scale >> 8).toByte
      else for i <- 1 until bytes.length by 2 do bytes(i) = (bytes(i) & 0x80 | 0x3d).toByte // BF16 near 0.05
      val seg = java.lang.foreign.Arena.global().allocate(bytes.length, 64)
      seg.copyFrom(java.lang.foreign.MemorySegment.ofArray(bytes))
      val w = TensorInfo("w", IArray(rows, cols), tpe, seg)
      // As the engine runs it, what became Q8_0 is multiplied with 8-bit inputs.
      for (device, tolerance) <- Seq((() => gpu, 1e-4), (() => gpuDefault, 0.02)) do
        compare(Seq(randomVector(n * cols, 72), new Array[Float](n * rows)), n * rows, tolerance, device()) { b => bufs =>
          b.matmul(bufs(0), n)(b.weight(w) -> bufs(1))
          bufs(1)
        }
  }

  test("G20-021 Hadamard rejects partial row blocks before writing") {
    val input = Array(0f, 0f, 3f, 4f, 0f, 0f)
    val out = Array.fill(input.length)(-7f)
    intercept[IllegalArgumentException](cpu.hadamard(input, 2, 3, 2, None, out))
    assertEquals(out.toList, List.fill(input.length)(-7f))
  }

  test("the Hadamard transform with signs: the device against the reference, and twice is once undone") {
    for (n, width, block) <- Seq((3, 2048, 512), (2, 6144, 512), (5, 64, 64), (1, 1024, 1024), (4, 96, 2)); signed <- Seq(true, false) do
      val signs = f32Tensor("signs", 1, width, Array.tabulate(width)(i => if (i * 7 + i / 3) % 3 == 0 then -1f else 1f))
      val x     = randomVector(n * width, 81)
      for device <- Seq(() => gpu, () => gpuDefault) do
        compare(Seq(x, new Array[Float](n * width)), n * width, 1e-5, device()) { b => bufs =>
          b.hadamard(bufs(0), n, width, block, Option.when(signed)(b.weight(signs)), bufs(1))
          bufs(1)
        }
      // Without signs the transform is its own inverse, also in place.
      val twice = run(gpu, Seq(x), n * width) { (b, bufs) =>
        b.hadamard(bufs(0), n, width, block, None, bufs(0))
        b.hadamard(bufs(0), n, width, block, None, bufs(0))
        bufs(0)
      }
      assert(relativeError(twice, x) < 1e-5)
    // By hand: two values become their sum and difference over the root of two.
    val pair = run(cpu, Seq(Array(3f, 1f)), 2)((b, bufs) => { b.hadamard(bufs(0), 1, 2, 2, None, bufs(0)); bufs(0) })
    assert(relativeError(pair, Array((4 / Math.sqrt(2)).toFloat, (2 / Math.sqrt(2)).toFloat)) < 1e-6)
  }

  test("residual: adding a sub-block's output, normalized or not, with a factor") {
    for (n, dim) <- Seq((1, 3840), (5, 1024), (3, 96)); normalized <- Seq(true, false); factor <- Seq(1f, 0.7f); device <- Seq(() => gpu, () => gpuDefault) do
      val gain = f32Tensor("gain", 1, dim, randomVector(dim, 61))
      compare(Seq(randomVector(n * dim, 62), randomVector(n * dim, 63)), n * dim, 1e-4, device()) { b => bufs =>
        b.residual(bufs(0), bufs(1), n, dim, Option.when(normalized)(b.weight(gain)), 1e-6f, factor)
        bufs(0)
      }
  }

  test("prepareQueries: norm per head and rotation in one step") {
    val lead = 2 // rows of another run, which must be left alone
    for
      (heads, headDim) <- Seq((16, 128), (8, 256), (16, 512), (6, 40))
      normalized       <- Seq(true, false)
      pairing          <- (everyPairTurns :+ RopePairing.SplitFront(Math.min(64, headDim / 8 * 4)))
      axes             <- Seq(false, true)
    do
      val n           = 3
      val gain        = f32Tensor("gain", 1, headDim, randomVector(headDim, 64))
      val frequencies = Array.tabulate(headDim / 2)(i => Math.pow(10000.0, -2.0 * i / headDim))
      val places      = Option.when(axes)(AxisPositions(Array.tabulate(3 * n)(i => 500 + 13 * i % 37), Array.tabulate(headDim / 2)(i => if i % 7 == 6 then -1 else i % 3)))
      for device <- Seq(() => gpu, () => gpuDefault) do
        compare(Seq(randomVector((lead + n) * heads * headDim, 65)), (lead + n) * heads * headDim, 1e-4, device()) { b => bufs =>
          b.prepareQueries(bufs(0), Span(lead, n, 4000), heads, headDim, Option.when(normalized)(b.weight(gain)), 1e-6f, Rotation(frequencies, pairing, places))
          bufs(0)
        }
  }

  test("storeKeysValues: keys normalized and turned, values normalized, straight into the cache") {
    val (heads, kvHeads, headDim, pos0, n, lead) = (8, 2, 128, 40, 3, 1)
    val width       = kvHeads * headDim
    val frequencies = Array.tabulate(headDim / 2)(i => Math.pow(10000.0, -2.0 * i / headDim))
    val gain        = f32Tensor("gain", 1, headDim, randomVector(headDim, 66))
    val rows        = lead + n
    for keyNorm <- Seq(true, false); valueNorm <- Seq(true, false); device <- Seq(() => gpu, () => gpuDefault) do
      val inputs = Seq(
        randomVector(rows * heads * headDim, 67), // q
        randomVector(rows * width, 68),           // new k
        randomVector(rows * width, 69),           // new v
        randomVector(pos0 * width, 70),           // cached k
        randomVector(pos0 * width, 71),           // cached v
        new Array[Float](rows * heads * headDim),
      )
      // What was stored shows in the attention that reads it.
      compare(inputs, rows * heads * headDim, 2e-3, device()) { b => bufs =>
        val cache = b.kvCache(256, Seq(width))
        val span  = Span(lead, n, pos0)
        b.kvStore(cache, 0, Span(0, pos0, 0), bufs(3), bufs(4))
        b.storeKeysValues(cache, 0, span, bufs(1), bufs(2), kvHeads, headDim, Option.when(keyNorm)(b.weight(gain)), Option.when(valueNorm)(b.weight(gain)), 1e-6f, Rotation(frequencies, RopePairing.SplitHalf))
        b.attention(bufs(0), cache, 0, span, heads, kvHeads, headDim, 0.09f, Int.MaxValue, bufs(5))
        bufs(5)
      }
  }

  // Rows that each belong to another sequence: caches of different lengths, in the second
  // layer of a cache, with and without a window that cuts the longer ones off.
  for window <- Seq(Int.MaxValue, 64); norms <- Seq(true, false); pairing <- Seq(RopePairing.SplitHalf, RopePairing.Adjacent) do
    test(s"attend takes sequences of one row each together (window $window, norms $norms, $pairing)") {
      val (heads, kvHeads, headDim, lead) = (8, 2, 128, 2)
      val lengths     = Seq(3, 40, 90, 150, 37, 1)
      val width       = kvHeads * headDim
      val frequencies = Array.tabulate(headDim / 2)(i => Math.pow(10000.0, -2.0 * i / headDim))
      val gain        = f32Tensor("gain", 1, headDim, randomVector(headDim, 81).map(v => 1f + 0.1f * v))
      val rows        = lead + lengths.length
      val inputs = Seq(
        randomVector(rows * heads * headDim, 82), // q
        randomVector(rows * width, 83),           // new k
        randomVector(rows * width, 84),           // new v
        new Array[Float](rows * heads * headDim),
      ) ++ lengths.zipWithIndex.flatMap((length, i) => Seq(randomVector(length * width, 85 + 2 * i), randomVector(length * width, 86 + 2 * i)))
      for device <- Seq(() => gpu, () => gpuDefault) do
        compare(inputs, rows * heads * headDim, 2e-3, device()) { b => bufs =>
          val sequences = lengths.zipWithIndex.map { (length, i) =>
            val cache = b.kvCache(256, Seq(64, width))
            b.kvStore(cache, 1, Span(0, length, 0), bufs(4 + 2 * i), bufs(5 + 2 * i))
            b.Sequence(cache, Span(lead + i, 1, length), None)
          }
          val norm = Option.when(norms)(b.weight(gain))
          b.attend(bufs(0), bufs(1), bufs(2), bufs(3), 1, sequences, heads, kvHeads, headDim, frequencies, pairing, norm, norm, norm, 1e-6f, 0.09f, window)
          bufs(3)
        }
    }

  for n <- batchSizes do
    test(s"normalizedMatmul and gatedMatmul with quantized weights, $n rows") {
      val t = firstTensor(GgmlType.Q4_K)
      assume(t.isDefined, "no local model with Q4_K tensors")
      val (rows, cols) = (t.get.rows, t.get.cols)
      val gain         = f32Tensor("gain", 1, cols, randomVector(cols, 72).map(v => 1f + 0.1f * v))
      val inputs       = Seq(randomVector(n * cols, 73), randomVector(n * cols, 74), new Array[Float](n * cols), new Array[Float](n * rows))
      def normalized(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.normalizedMatmul(bufs(0), b.weight(gain), n, cols, 1e-6f, bufs(2))(b.weight(t.get) -> bufs(3))
        bufs(3)
      def gated(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.gatedMatmul(bufs(0), bufs(1), n, cols, Activation.Silu)(b.weight(t.get) -> bufs(3))
        bufs(3)
      for step <- Seq(normalized, gated) do
        compare(inputs, n * rows, 1e-4)(b => step(b))
        // The engine's path: 8-bit inputs for a few rows, as plain integer products.
        compare(inputs, n * rows, 0.02, gpuDefault)(b => step(b))
      // A layer may have float weights beside quantized ones: then the normalized rows are
      // wanted as floats and in 8-bit form, which a few rows get in one step.
      val beside = f32Tensor("beside", 24, cols, randomVector(24 * cols, 76))
      val mixed  = Seq(randomVector(n * cols, 73), new Array[Float](n * cols), new Array[Float](n * rows), new Array[Float](n * 24))
      for (which, elems, floatWeights) <- Seq((2, n * rows, false), (3, n * 24, true)) do
        def both(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
          b.normalizedMatmul(bufs(0), b.weight(gain), n, cols, 1e-6f, bufs(1))(b.weight(t.get) -> bufs(2), b.weight(beside) -> bufs(3))
          bufs(which)
        compare(mixed, elems, 1e-4)(b => both(b))
        compare(mixed, elems, if floatWeights && n <= 8 then 1e-4 else 0.02, gpuDefault)(b => both(b))
      // The same products added to what is there, as a sub-block adds to the residual stream:
      // for a few rows the engine's kernels add as they multiply.
      val stream = Seq(randomVector(n * cols, 73), randomVector(n * cols, 74), randomVector(n * rows, 75), new Array[Float](n * rows))
      def added(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.matmulAdding(bufs(0), n)(b.weight(t.get), rows, bufs(2), bufs(3))
        bufs(2)
      def gatedAdded(b: Backend)(bufs: Seq[b.Buf]): b.Buf =
        b.gatedMatmulAdding(bufs(0), bufs(1), n, cols, Activation.Silu)(b.weight(t.get), rows, bufs(2), bufs(3))
        bufs(2)
      for step <- Seq(added, gatedAdded) do
        compare(stream, n * rows, 1e-4)(b => step(b))
        compare(stream, n * rows, 0.02, gpuDefault)(b => step(b))
    }
