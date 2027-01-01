package scallama.model

import scallama.{CardSuite, Fixtures, Top}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

/** Muse Glimmer's DFlash2 on a small made-up pair, against `DFlashReference`, which computes the
  * same block in Double from the whole context.
  */
class DFlashBlockSuite extends CardSuite, DFlashChecks:
  private val pair = TinyDFlash()
  // In the formats of the published files a matrix needs rows of 256 values.
  private val published = TinyDFlash(dim = 256, headDim = 128, ffn = 256, published = true)
  private val longest   = pair.blockSize - 1
  // Longer than a ring, so that a pass is appended in two parts.
  private val pass = 40

  /** Rows that the layers of a target could leave. The window reaches 19 rows back and a layer keeps
    * 35, so 80 rows go around twice.
    */
  private def rowsFor(pair: TinyDFlash): Array[Float] = Fixtures.randomVector(80 * pair.stateWidth, seed = 5L)
  private val states = rowsFor(pair)

  /** What one draft showed: the rows after each layer, the logits, and each mask's candidates by sequence. */
  private final class Seen extends DFlashBlock.Trace:
    val layers     = ArrayBuffer.empty[Array[Float]]
    val scores     = ArrayBuffer.empty[Array[Float]]
    val candidates = ArrayBuffer.empty[(Int, Top)]
    def layer(index: Int, states: Array[Float]): Unit = layers += states
    def logits(values: Array[Float]): Unit = scores += values
    def of(sequence: Int): Seq[Top] = candidates.iterator.collect { case (`sequence`, top) => top }.toSeq

  /** The draft of a target whose layers `taps` leave the rows of `states`. */
  private final class Draft[M <: Transformer & Singleton](val block: DFlashBlock[M], taps: Seq[Int], pair: TinyDFlash, states: Array[Float]):
    import block.model.layerPass
    import pair.{stateWidth as width}

    /** Reads the target rows from `from` until `until` in passes. A layer that the draft does not read leaves no number. */
    def read(cache: block.Cache, from: Int, until: Int): Unit =
      for at <- from until until by pass do
        val rows = (until - at).min(pass)
        for layer <- 0 until pair.targetDepth do
          val tap  = taps.indexOf(layer)
          val left = Array.tabulate(rows * pair.dim) { i =>
            if tap < 0 then Float.NaN else states((at + i / pair.dim) * width + tap * pair.dim + i % pair.dim)
          }
          layerPass.backend.write(layerPass.x, left, left.length)
          block.take(layer, rows)
        block.append(cache, at, first = 0, rows)

    def after(rows: Int): block.Cache =
      val cache = block.newCache()
      read(cache, 0, rows)
      cache

    /** Takes the best candidate of every mask, as long as `take` lets it. */
    def propose(lanes: Seq[(block.Cache, Int, Int)], length: Int, take: (Int, Int) => Boolean = (_, _) => true): Seen =
      val seen = Seen()
      block.propose(lanes.map(block.Lane(_, _, _)).toIndexedSeq, length, Some(seen)) { (sequence, top) =>
        val before = seen.of(sequence).length
        seen.candidates += sequence -> top
        Option.when(take(sequence, before))(top.indices.head)
      }
      seen

  private def withDraft(blocks: Int, pair: TinyDFlash = pair, backend: => Backend = CpuBackend())(run: Draft[?] => Unit): Unit =
    pair.withFiles { (target, draft) =>
      Using.resource(backend) { on =>
        val model  = Transformer(on, target, maxBatch = pass)
        val config = DFlashConfig.from(draft, target, model.config)
        run(Draft(DFlashBlock[model.type](model, draft, config, blocks, longest, passRows = pass), config.taps, pair, rowsFor(pair)))
      }
    }

  test("the rows after each layer, the logits and the corrected candidates agree with a calculation in Double") {
    withDraft(blocks = 1) { draft =>
      for rows <- Seq(1, 5, 19, 20, 35, 36, 80); length <- Seq(1, 4, longest) do
        val pending  = (rows * 7 + length) % pair.mask
        val expected = DFlashReference(pair, states.take(rows * pair.stateWidth), pending, length)
        val seen     = draft.propose(Seq((draft.after(rows), rows, pending)), length)
        val what     = s"$rows rows, $length proposals"
        for (layer, i) <- expected.states.zipWithIndex do near(seen.layers(i), layer, s"$what, layer $i")
        near(seen.scores.head, expected.logits, s"$what, logits")
        sameChoices(seen.of(0), expected.selected, what)
    }
  }

  test("drafts between the parts of a context leave nothing behind") {
    withDraft(blocks = 1) { draft =>
      val cache = draft.block.newCache()
      val ends  = Seq(3, 4, 20, 27, 58, 80)
      for (from, until) <- (0 +: ends).zip(ends) do
        draft.read(cache, from, until)
        val seen = draft.propose(Seq((cache, until, 9)), length = 6)
        sameChoices(seen.of(0), DFlashReference(pair, states.take(until * pair.stateWidth), 9, 6).selected, s"after $until rows")
    }
  }

  test("sequences of different lengths draft together as they do alone") {
    withDraft(blocks = 3) { draft =>
      val (lengths, pending) = (Seq(2, 47, 21), Seq(5, 11, 40))
      val seen = draft.propose(lengths.zip(pending).map((rows, next) => (draft.after(rows), rows, next)), length = 7)
      for ((rows, next), i) <- lengths.zip(pending).zipWithIndex do
        sameChoices(seen.of(i), DFlashReference(pair, states.take(rows * pair.stateWidth), next, 7).selected, s"sequence $i")
    }
  }

  test("a refused proposal ends the draft of its sequence and of no other") {
    withDraft(blocks = 2) { draft =>
      val lanes = Seq((draft.after(12), 12, 3), (draft.after(30), 30, 8))
      val seen  = draft.propose(lanes, length = 5, take = (sequence, before) => sequence == 1 || before < 2)
      assertEquals((seen.of(0).length, seen.of(1).length), (3, 5))
      sameChoices(seen.of(1), DFlashReference(pair, states.take(30 * pair.stateWidth), 8, 5).selected, "the other sequence")
    }
  }

  test("proposals beyond the score rows that fit are refused, and the largest that fits is accepted") {
    withDraft(blocks = 3) { draft =>
      val lanes = Seq(2, 47, 21).zipWithIndex.map((rows, i) => (draft.after(rows), rows, i + 1))
      val fits = Transformer.MaxLogitRows / lanes.size
      val _ = intercept[IllegalArgumentException] {
        draft.propose(lanes, length = longest)
      }
      draft.propose(lanes, length = fits): Unit
      val _ = intercept[IllegalArgumentException] {
        draft.propose(lanes, length = fits + 1)
      }
    }
    withDraft(blocks = 4) { draft =>
      val lanes = Seq(2, 47, 21, 30).zipWithIndex.map((rows, i) => (draft.after(rows), rows, i + 1))
      val fits  = Transformer.MaxLogitRows / lanes.size
      assertEquals(fits * lanes.size, Transformer.MaxLogitRows)
      draft.propose(lanes, length = fits): Unit
    }
  }

  test("the formats of the published files give the same block") {
    withDraft(blocks = 1, published)(draft => check(draft, published, Rounding))
  }

  for (exact, within) <- OnCard; (made, name) <- Seq(pair -> "F32", published -> "the published formats") do
    test(s"the card computes a block of $name, ${if exact then "exact" else "as it runs by default"}") {
      assume(Fixtures.hasCuda, "no CUDA device")
      withDraft(blocks = 1, made, CudaBackend(exact = exact))(draft => check(draft, made, within))
    }

  /** The rows after each layer, the logits and the clear choices of a few drafts. */
  private def check(draft: Draft[?], pair: TinyDFlash, within: Double): Unit =
    // Where a choice is close, the comparison of a draft ends. Every length has clear ones after some of these tokens.
    val compared = for rows <- Seq(1, 20, 80) yield
      val clear = for pending <- Seq(9, 7, 11) yield
        val expected = DFlashReference(pair, rowsFor(pair).take(rows * pair.stateWidth), pending, longest)
        val seen     = draft.propose(Seq((draft.after(rows), rows, pending)), longest)
        val what     = s"$rows rows, token $pending"
        for (layer, i) <- expected.states.zipWithIndex do near(seen.layers(i), layer, s"$what, layer $i", within)
        near(seen.scores.head, expected.logits, s"$what, logits", within)
        sameClearChoices(seen.of(0), expected.selected, what, within)
      clear.sum
    assert(compared.forall(_ > 0) && compared.sum > longest, s"$compared choices were clear")

  test("the correction of the selector changes at least one choice in these drafts") {
    val changed = for rows <- Seq(5, 19, 36, 80) yield
      val expected = DFlashReference(pair, states.take(rows * pair.stateWidth), 9, longest)
      expected.logits.grouped(pair.vocab).zip(expected.selected).count((raw, row) => raw.indexOf(raw.max) != row.head._1)
    assert(changed.sum > 0, changed)
  }
