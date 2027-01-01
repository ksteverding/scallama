package scallama.model

import scallama.{CardSuite, Fixtures}
import scallama.backend.{CpuBackend, EarlyLaunches, KvCacheType}
import scallama.cuda.CudaBackend
import scala.util.Using

/** A sequence whose keys and values lie in shared pages computes what it computes with a
  * cache in one piece: the logits of its prompt and of every token after it are the same
  * bits, for one sequence and for two that decode together, by whichever kernel attention
  * takes. And passes that the device is given ahead change nothing in them. The same for
  * keys and values kept in 8 bits, against the 8-bit cache in one piece.
  */
class PagedDecodeSuite extends CardSuite:
  test("the layers share one attention batch for each pass's active slots") {
    val planned = scala.collection.mutable.ListBuffer.empty[Int]
    val cpu = new CpuBackend():
      override private[scallama] def attentionBatch(sequences: Seq[Sequence]): AttentionBatch =
        planned += sequences.size
        super.attentionBatch(sequences)
    Using.resource(cpu) { backend =>
      SlidingWindowFixture.modelFile(37, everywhere = true) { file =>
        val model = Transformer(backend, file, maxBatch = 8)
        val slots = Vector.fill(4)(model.newSession(32, paged = true, SessionCache.First, cuts = false, pages = false))
        for width <- Seq(1, 2, 4, 2, 1) do
          planned.clear()
          model.evalTogether(slots.take(width).map(_ -> Array(Input.token(1))))
          assertEquals(planned.toList, List(width))
      }
    }
  }

  // A prompt that ends in its third page, and tokens across two more borders of pages.
  private val prompt = Array.tabulate(150)(i => 11 + (i * 7) % 97)
  private val steps  = 120

  /** What a greedy generation computes, how many of its passes were given ahead, and how many
    * rows of its steps (not of its prompt) had their pages copied before they were read.
    */
  private final case class Decoded(logits: Seq[Array[Float]], ahead: Long, missed: Long, gathered: Long = 0L)

  /** The logits behind the prompt and behind each of `steps` tokens, each token the likeliest
    * after the one before, for `sequences` sequences that decode together (the second with
    * a longer prompt), and how many of the passes the device was given ahead.
    */
  private def decoded(paged: Boolean, attentionBy: Option[String] = None, sequences: Int = 1, foresight: Boolean = true,
      kv: KvCacheType = KvCacheType.Auto): Decoded =
    // (The card's state said, so that what the engine tries at work does not differ between two runs.)
    Using.resource(CudaBackend(attentionBy = attentionBy, foresight = foresight, powerThrottled = Some(false), kvCacheType = kv)) { gpu =>
      val model    = Transformer(gpu, Fixtures.quantized.get, maxBatch = 128)
      val sessions = Seq.tabulate(sequences)(_ => model.newSession(512, paged, SessionCache.First, cuts = false, pages = false))
      val first    = sessions.zipWithIndex.map((session, i) => session.eval(Input.tokens(prompt ++ prompt.take(37 * i))).clone())
      def likeliest(logits: Array[Float]): Int = logits.indices.maxBy(logits(_))
      val before = gpu.pagedAttentionUsage.gatheredRows
      val later = Iterator.iterate(first)(before => model.evalTogether(sessions.zip(before).map((session, logits) => session -> Array(Input.token(likeliest(logits))))).map(_.clone()))
        .slice(1, steps + 1).toSeq
      val EarlyLaunches(ahead, missed) = gpu.foreseenPasses.getOrElse(EarlyLaunches(0L, 0L))
      Decoded(first ++ later.flatten, ahead, missed, gpu.pagedAttentionUsage.gatheredRows - before)
    }

  private def same(got: Decoded, wanted: Decoded, clue: String): Unit =
    assertEquals(got.logits.size, wanted.logits.size)
    assert(wanted.logits.forall(_.forall(_.isFinite)), clue)
    val differs = got.logits.indices.find(i => !java.util.Arrays.equals(got.logits(i), wanted.logits(i)))
    assertEquals(differs, None, s"the first pass whose logits differ, $clue")

  // As the engine chooses with nothing measured (a row by the kernel for a few rows, a
  // prompt by the kernel for batches), by the kernel for batches alone, and row by row.
  for (way, sequences) <- Seq((None, 1), (Some("kernel"), 1), (Some("rows"), 1), (None, 2), (Some("kernel"), 2)) do
    test(s"$sequences sequence(s) in pages decode to the logits of a cache in one piece, bit for bit (attention: ${way.getOrElse("as chosen")})") {
      assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "needs a model and CUDA")
      same(decoded(paged = true, way, sequences), decoded(paged = false, way, sequences), s"attention $way, $sequences sequence(s)")
    }

  // The pages begin at positions 192 and 256: there a pass is walked, and the two after it.
  for (way, sequences) <- Seq((None, 1), (Some("kernel"), 1), (Some("kernel"), 2)) do
    test(s"$sequences sequence(s) in pages: passes given ahead compute what walked ones do, and as many are ahead as without pages but at a page's border (attention: ${way.getOrElse("as chosen")})") {
      assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "needs a model and CUDA")
      val walked = decoded(paged = true, way, sequences, foresight = false)
      val ahead  = decoded(paged = true, way, sequences)
      val whole  = decoded(paged = false, way, sequences)
      same(ahead, walked, s"ahead against walked, attention $way, $sequences sequence(s)")
      assertEquals((walked.ahead, walked.missed), (0L, 0L))
      // Each border of a page costs three passes that are walked, for every sequence that crosses one.
      val borders = 2 * sequences
      assert(ahead.ahead >= whole.ahead - 3 * borders && ahead.ahead > steps / 2, clues(ahead.ahead, ahead.missed, whole.ahead, whole.missed))
      assert(ahead.missed <= whole.missed, clues(ahead.ahead, ahead.missed, whole.ahead, whole.missed))
    }

  // Keys and values in 8 bits, with nothing forced and nothing measured: the pages are read
  // through their tables by one sequence as by two, with the bits of the 8-bit cache in one
  // piece, and the steps are given ahead as its steps are, but at a page's border.
  for sequences <- Seq(1, 2) do
    test(s"$sequences sequence(s) in 8-bit pages decode to the logits of an 8-bit cache in one piece, bit for bit, with passes given ahead and walked") {
      assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "needs a model and CUDA")
      assume(sys.env.get("SCALLAMA_PAGED_ATTENTION").forall(_.isEmpty) && sys.env.get("SCALLAMA_Q8_ATTENTION").forall(_.isEmpty), "the engine's own route")
      val whole  = decoded(paged = false, sequences = sequences, kv = KvCacheType.Q8)
      val ahead  = decoded(paged = true, sequences = sequences, kv = KvCacheType.Q8)
      val walked = decoded(paged = true, sequences = sequences, foresight = false, kv = KvCacheType.Q8)
      same(ahead, whole, s"8-bit pages against the 8-bit cache in one piece, $sequences sequence(s)")
      same(ahead, walked, s"8-bit pages ahead against walked, $sequences sequence(s)")
      assertEquals((walked.ahead, walked.missed), (0L, 0L))
      // No step copies its pages: every one reads them through its table.
      assertEquals((ahead.gathered, walked.gathered), (0L, 0L))
      val borders = 2 * sequences
      assert(ahead.ahead >= whole.ahead - 3 * borders && ahead.ahead > steps / 2, clues(ahead.ahead, ahead.missed, whole.ahead, whole.missed))
    }

  // What changes a table between two steps: a prefix borrowed from another sequence, a rewind
  // into a page the two share (copied at the next write), a sequence that pauses.
  for kv <- Seq(KvCacheType.Auto, KvCacheType.Q8) do test(s"a borrowed prefix, a rewind into a shared page and steps alone or together: the same with passes given ahead as walked (cache: $kv)") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "needs a model and CUDA")
    def run(foresight: Boolean): Decoded =
      Using.resource(CudaBackend(foresight = foresight, powerThrottled = Some(false), kvCacheType = kv)) { gpu =>
        val model = Transformer(gpu, Fixtures.quantized.get, maxBatch = 128)
        assume(model.canSharePrefixes)
        def slot() = model.newSession(512, paged = true, SessionCache.First, cuts = false, pages = false)
        val (donor, reader, third) = (slot(), slot(), slot())
        val inputs = Input.tokens(prompt)
        def likeliest(logits: Array[Float]): Int = logits.indices.maxBy(logits(_))
        /** `count` steps of the sessions together, each from the logits it had last. */
        def steps(sessions: Seq[model.Session], from: Seq[Array[Float]], count: Int): Seq[Seq[Array[Float]]] =
          Iterator.iterate(from)(before => model.evalTogether(sessions.zip(before).map((session, logits) => session -> Array(Input.token(likeliest(logits))))).map(_.clone()))
            .slice(1, count + 1).toSeq
        val thirdScores = third.eval(inputs.take(80)).clone()
        val first  = donor.eval(inputs).clone()
        // The reader takes the donor's first two pages and reads the rest itself.
        reader.borrow(donor, inputs, 128)
        val second = reader.eval(inputs.drop(128) ++ Input.tokens(Array(5, 6, 7, 8, 9, 10, 11, 12, 13, 14))).clone()
        val both   = steps(Seq(donor, reader), Seq(first, second), 45) // the reader begins a page at 192
        // The donor goes back into the second page, which the reader still has: copied when it writes.
        assertEquals(donor.truncate(100), 100)
        val again  = donor.eval(Input.tokens(Array(21, 22, 23))).clone()
        val alone  = steps(Seq(donor), Seq(again), 40)                 // the donor begins a page at 128
        val after  = steps(Seq(reader, donor), Seq(both.last(1), alone.last(0)), 30)
        // A slot joins a warm pair, then leaves it. Both width changes retire the old graph.
        val three  = steps(Seq(reader, donor, third), after.last :+ thirdScores, 12)
        val pair   = steps(Seq(reader, donor), three.last.take(2), 12)
        val EarlyLaunches(ahead, missed) = gpu.foreseenPasses.getOrElse(EarlyLaunches(0L, 0L))
        Decoded(Seq(first, second, again) ++ (both ++ alone ++ after ++ three ++ pair).flatten, ahead, missed)
      }
    val (ahead, walked) = (run(foresight = true), run(foresight = false))
    same(ahead, walked, "ahead against walked")
    assertEquals((walked.ahead, walked.missed), (0L, 0L))
    assert(ahead.ahead > 60, clues(ahead.ahead, ahead.missed))
  }
