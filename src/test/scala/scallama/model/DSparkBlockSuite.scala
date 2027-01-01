package scallama.model

import scallama.{CardSuite, Fixtures, Inkling2Fixtures, Top}
import scallama.backend.{Backend, CpuBackend}
import scallama.model.inkling2.{Inkling2Ops, Inkling2Weights}
import scala.collection.mutable.ArrayBuffer
import scala.concurrent.duration.DurationInt
import scala.util.Using

/** Inkling 2 Mini's DSpark block and recurrent Markov head against `DSparkReference` (Double). */
class DSparkBlockSuite extends CardSuite, DSparkChecks:
  // The first run on a card can also compile the kernels.
  override val cardLimit = 2.minutes

  private val pair      = TinyDSpark()
  private val published = TinyDSpark(published = true)
  private val longest   = pair.blockSize - 1
  private val pass      = 24
  private val maxRows   = pair.context - pair.blockSize // 56 rows, multiple ring wraps (ring = 20)

  private lazy val targetWeights: Inkling2Weights = Inkling2Fixtures.withTiny((_, w) => w)

  /** Synthetic raw states for all 4 taps across `maxRows` context positions. The fourth tap is
    * raw pre-`output_norm` input so `takeAfter`'s RMSNorm is exercised too.
    */
  private val rawStates: Array[Float] = Fixtures.randomVector(maxRows * pair.stateWidth, seed = 17L)

  /** The corresponding states after applying `output_norm` to the fourth tap, matching what
    * `DSparkBlock.takeAfter` writes.
    */
  private lazy val normedStates: Array[Float] =
    val out = rawStates.clone()
    val w = targetWeights
    val lastTap = pair.targetLayers.size - 1
    for r <- 0 until maxRows do
      val off = r * pair.stateWidth + lastTap * pair.dim
      val slice = java.util.Arrays.copyOfRange(rawStates, off, off + pair.dim)
      val normed = Inkling2Ops.rmsNorm(slice, Some(w.outputNorm), w.config.rmsEps)
      System.arraycopy(normed, 0, out, off, pair.dim)
    out

  private final class Seen extends DSparkBlock.Trace:
    val layers = ArrayBuffer.empty[Array[Float]]
    val states = ArrayBuffer.empty[Array[Float]]
    val scores = ArrayBuffer.empty[Array[Float]]
    val picked = ArrayBuffer.empty[Int]
    val tops   = ArrayBuffer.empty[Top]
    def layer(index: Int, values: Array[Float]): Unit = layers += values
    def state(step: Int, values: Array[Float]): Unit  = states += values
    def logits(step: Int, values: Array[Float]): Unit = scores += values

  private final class Harness[M <: Transformer & Singleton](val block: DSparkBlock[M], pair: TinyDSpark):
    import block.model.layerPass
    import pair.{dim, stateWidth as width}
    private val taps = block.config.taps
    private val lastVisit = block.model.config.layers - 1

    def read(cache: block.Cache, from: Int, until: Int, raw: Array[Float] = rawStates): Unit =
      for at <- from until until by pass do
        val rows = (until - at).min(pass)
        for visit <- 0 until block.model.config.layers do
          val tap = taps.indexOf(visit)
          val values = Array.tabulate(rows * dim) { i =>
            if tap < 0 then Float.NaN else raw((at + i / dim) * width + tap * dim + i % dim)
          }
          layerPass.backend.write(layerPass.x, values, values.length)
          block.takeBefore(visit, rows)
          if visit == lastVisit then
            val lastTap = taps.length - 1
            val preNorm = Array.tabulate(rows * dim)(i => raw((at + i / dim) * width + lastTap * dim + i % dim))
            layerPass.backend.write(layerPass.x, preNorm, preNorm.length)
          block.takeAfter(visit, rows)
        block.append(cache, at, first = 0, rows)

    def after(rows: Int, raw: Array[Float] = rawStates): block.Cache =
      val cache = block.newCache()
      read(cache, 0, rows, raw)
      cache

    def propose(cache: block.Cache, position: Int, pending: Int, length: Int, k: Option[Int] = None,
        take: (Int, Int) => Boolean = (_, _) => true): Seen =
      val seen = Seen()
      block.propose(cache, position, pending, length, k, Some(seen)) {
        case top: Top =>
          seen.tops += top
          val token = top.indices.head
          val step = seen.picked.length
          if take(step, token) then { seen.picked += token; Some(token) } else None
        case logits: Array[Float] =>
          val token = scallama.argMax(logits)
          val step = seen.picked.length
          if take(step, token) then { seen.picked += token; Some(token) } else None
      }
      seen

  private def withBlock(made: TinyDSpark = pair, backend: => Backend = CpuBackend())(run: Harness[?] => Unit): Unit =
    made.withFiles { (target, draft) =>
      Using.resource(backend) { on =>
        val model  = Transformer(on, target, maxBatch = pass)
        val config = DSparkConfig.from(draft, target, model.config)
        run(Harness(DSparkBlock[model.type](model, draft, config, longest, passRows = pass, positions = made.context), made))
      }
    }

  private def checkTrace(seen: Seen, expected: DSparkReference.Result, what: String, within: Double = Rounding): Unit =
    assertEquals(seen.layers.length, expected.layers.length, s"$what: layer count")
    for (got, want, i) <- seen.layers.zip(expected.layers).zipWithIndex.map { case ((a, b), i) => (a, b, i) } do
      near(got, want, s"$what, layer $i", within)
    assertEquals(seen.states.length, expected.states.length, s"$what: state count")
    for (got, want, i) <- seen.states.zip(expected.states).zipWithIndex.map { case ((a, b), i) => (a, b, i) } do
      near(got, want, s"$what, recurrent state $i", within)
    assertEquals(seen.scores.length, expected.logits.length, s"$what: logits count")
    for (got, want, i) <- seen.scores.zip(expected.logits).zipWithIndex.map { case ((a, b), i) => (a, b, i) } do
      near(got, want, s"$what, logits $i", within)
    if within <= PublishedRounding then
      assertEquals(seen.picked.toVector, expected.tokens, s"$what: chosen tokens")

  test("block states after every layer, recurrent state after every proposal and logits agree with Double") {
    withBlock() { h =>
      // 12 == preceding, 13 == preceding + 1 (first windowed drop), 20 == ring cap, 21 == wrap, 56 == multiple wraps
      for rows <- Seq(1, 5, 12, 13, 20, 21, 40, maxRows); length <- Seq(1, 4, longest) do
        val pending  = (rows * 7 + length * 3) % pair.vocab
        val expected = DSparkReference(pair, targetWeights, normedStates.take(rows * pair.stateWidth), pending, length)
        val seen     = h.propose(h.after(rows), rows, pending, length)
        checkTrace(seen, expected, s"$rows rows, $length proposals")
    }
  }

  test("a block of four proposals is not the first four of a block of seven") {
    withBlock() { h =>
      for rows <- Seq(5, 25) do
        val cache   = h.after(rows)
        val pending = (rows * 11) % pair.vocab
        val four    = h.propose(cache, rows, pending, length = 4)
        val seven   = h.propose(cache, rows, pending, length = 7)
        val ref4    = DSparkReference(pair, targetWeights, normedStates.take(rows * pair.stateWidth), pending, length = 4)
        val ref7    = DSparkReference(pair, targetWeights, normedStates.take(rows * pair.stateWidth), pending, length = 7)
        checkTrace(four, ref4, s"$rows rows, length 4")
        checkTrace(seven, ref7, s"$rows rows, length 7")

        val sharedElems = 5 * pair.dim
        for layer <- 0 until pair.layers do
          val diff = (0 until sharedElems).map(i => math.abs(four.layers(layer)(i) - seven.layers(layer)(i))).max
          assert(diff > 1e-3f, s"$rows rows, layer $layer: length 4 and first 5 rows of length 7 must differ (diff=$diff)")
        for step <- 0 until 4 do
          val diff = four.scores(step).indices.map(i => math.abs(four.scores(step)(i) - seven.scores(step)(i))).max
          assert(diff > 1e-3f, s"$rows rows, proposal $step: logits of block 4 and block 7 must differ (diff=$diff)")
    }
  }

  test("windowed layers drop positions before position - preceding for every block row while the global layer keeps them") {
    withBlock() { h =>
      for rows <- Seq(pair.preceding + 1, 30) do
        val outside = rows - pair.preceding - 1
        val inside  = rows - pair.preceding
        val pending = 19

        def perturbed(row: Int): Array[Float] =
          val copy = rawStates.clone()
          val off  = row * pair.stateWidth
          for i <- 0 until pair.stateWidth do copy(off + i) += 3.5f
          copy

        val base = h.propose(h.after(rows, rawStates), rows, pending, longest)
        val out  = h.propose(h.after(rows, perturbed(outside)), rows, pending, longest)
        val in   = h.propose(h.after(rows, perturbed(inside)), rows, pending, longest)

        // Layer 0 (windowed): changing `outside` must leave ALL block rows bit-identical; changing `inside` must change EVERY row.
        val outDiffL0 = base.layers(0).indices.map(i => math.abs(base.layers(0)(i) - out.layers(0)(i))).max
        assertEquals(outDiffL0, 0f, s"rows=$rows: windowed layer 0 must not see row $outside")
        for r <- 0 until pair.blockSize do
          val rowDiff = (0 until pair.dim).map(c => math.abs(base.layers(0)(r * pair.dim + c) - in.layers(0)(r * pair.dim + c))).max
          assert(rowDiff > 1e-3f, s"rows=$rows: windowed layer 0 row $r must see row $inside (diff=$rowDiff)")

        // Layer 1 (global): changing `outside` MUST change layer 1 output.
        val outDiffL1 = base.layers(1).indices.map(i => math.abs(base.layers(1)(i) - out.layers(1)(i))).max
        assert(outDiffL1 > 1e-3f, s"rows=$rows: global layer 1 must see row $outside (diff=$outDiffL1)")
    }
  }

  test("multi-part context appends with drafts in between leave nothing behind") {
    withBlock() { h =>
      val cache = h.block.newCache()
      val ends  = Seq(3, 4, 13, 21, 35, maxRows)
      for (from, until) <- (0 +: ends).zip(ends) do
        h.read(cache, from, until)
        for length <- Seq(4, longest) do
          val seen     = h.propose(cache, until, pending = 11, length = length)
          val expected = DSparkReference(pair, targetWeights, normedStates.take(until * pair.stateWidth), pending = 11, length = length)
          checkTrace(seen, expected, s"incremental after $until rows, length $length")
    }
  }

  test("a rejected proposal stops the Markov recurrence early") {
    withBlock() { h =>
      val rows  = 21
      val cache = h.after(rows)
      val seen  = h.propose(cache, rows, pending = 13, length = 6, take = (step, _) => step < 2)
      val expected = DSparkReference(pair, targetWeights, normedStates.take(rows * pair.stateWidth), pending = 13, length = 6,
        choose = (step, row) => Option.when(step < 2)(DSparkReference.argmax(row)))
      assertEquals(seen.scores.length, 3)
      assertEquals(seen.states.length, 3)
      assertEquals(seen.picked.length, 2)
      checkTrace(seen, expected, "stopped at step 2")
    }
  }

  test("top-k candidates match full logits") {
    withBlock() { h =>
      val rows = 25
      val cache = h.after(rows)
      val seen = h.propose(cache, rows, pending = 17, length = 5, k = Some(16))
      val expected = DSparkReference(pair, targetWeights, normedStates.take(rows * pair.stateWidth), pending = 17, length = 5)
      assertEquals(seen.tops.length, 5)
      for (top, i) <- seen.tops.zipWithIndex do
        sameTop(top, expected.logits(i), s"top-16 step $i")
    }
  }

  test("the BF16 published format agrees with Double") {
    withBlock(published) { h =>
      for rows <- Seq(1, 13, 21, 50); length <- Seq(4, longest) do
        val pending  = (rows * 5 + length) % published.vocab
        val expected = DSparkReference(published, targetWeights, normedStates.take(rows * published.stateWidth), pending, length)
        val seen     = h.propose(h.after(rows), rows, pending, length)
        checkTrace(seen, expected, s"BF16 $rows rows, $length proposals", PublishedRounding)
    }
  }

  test("the Markov head changes at least one choice in these drafts") {
    val changed = for rows <- Seq(5, 13, 25, 50) yield
      val ref = DSparkReference(pair, targetWeights, normedStates.take(rows * pair.stateWidth), pending = 11, length = longest)
      // Compare with step 0..longest-1 logits vs base logits (output_norm + target unembed alone)
      val lastLayer = ref.layers.last
      val unpaddedOut = java.util.Arrays.copyOf(targetWeights.output, pair.vocab * pair.dim)
      val norm = pair.draft("output_norm.weight")
      (0 until longest).count { step =>
        val row = java.util.Arrays.copyOfRange(lastLayer, (step + 1) * pair.dim, (step + 2) * pair.dim)
        val meanSq = row.map(v => v * v).sum / row.length
        val inv = 1.0 / math.sqrt(meanSq + pair.eps)
        val h = Array.tabulate(pair.dim)(c => row(c) * inv * norm(c))
        val base = Array.tabulate(pair.vocab)(v => (0 until pair.dim).map(c => h(c) * unpaddedOut(v * pair.dim + c)).sum)
        DSparkReference.argmax(base) != ref.tokens(step)
      }
    assert(changed.sum > 0, s"Markov head changed $changed choices")
  }

  for (exact, within) <- OnCard; (made, name) <- Seq(pair -> "F32", published -> "BF16") do
    test(s"the card computes a DSpark block of $name, ${if exact then "exact" else "as it runs by default"}") {
      assume(Fixtures.hasCuda, "no CUDA device")
      withBlock(made, openCard(targetWeights, exact)) { h =>
        for rows <- Seq(1, 13, 21, 50); length <- Seq(4, longest) do
          val pending = (rows * 7 + length) % made.vocab
          val seen = h.propose(h.after(rows), rows, pending, length)
          // Feed the card's own chosen tokens into the reference when rounding can break a near tie.
          val expected = DSparkReference(made, targetWeights, normedStates.take(rows * made.stateWidth), pending, length,
            choose = (step, _) => seen.picked.lift(step))
          checkTrace(seen, expected, s"CUDA $name exact=$exact $rows rows, $length proposals", within)
      }
    }
