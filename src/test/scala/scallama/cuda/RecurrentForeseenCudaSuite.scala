package scallama.cuda

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Fixtures}
import scallama.backend.EarlyLaunches
import scallama.gguf.GgufFile
import scallama.model.{Fork, Input, LogitRows, RecurrentModelFile, Sources, Transformer}

/** Steps given to the card ahead against steps launched one by one, bit for bit, for a model that
  * remembers the last inputs of its short convolutions: for one and several conversations, and
  * across marks, rewinds, forks, draft checks, the end of a conversation and a missed prediction.
  */
class RecurrentForeseenCudaSuite extends CardSuite:
  override val cardLimit = 10.minutes

  private def assertBitEqual(actual: Array[Float], expected: Array[Float], label: String): Unit =
    assertEquals(actual.length, expected.length, label)
    for i <- actual.indices do
      assertEquals(java.lang.Float.floatToRawIntBits(actual(i)), java.lang.Float.floatToRawIntBits(expected(i)),
        s"$label logit $i: got ${actual(i)}, expected ${expected(i)}")

  /** Runs `steps` steps for `requests` conversations with and without steps given ahead. */
  private def checkReplay(file: GgufFile, label: String, requests: Int, steps: Int, exact: Boolean,
      context: Int = 64, maxBatch: Int = 16): Unit =
    Using.resources(CudaBackend(exact = exact, foresight = false), CudaBackend(exact = exact, foresight = true)) { (direct, replay) =>
      val dm = Transformer(direct, file, maxBatch = maxBatch, positions = context)
      val rm = Transformer(replay, file, maxBatch = maxBatch, positions = context)
      direct.prefetch(0L)
      replay.prefetch(0L)
      val ds = Vector.fill(requests)(dm.newSession(context))
      val rs = Vector.fill(requests)(rm.newSession(context))
      try
        val prompt = Input.tokens(Array(1, 2, 4, 5))
        dm.evalTogether(ds.map(_ -> prompt)): Unit
        rm.evalTogether(rs.map(_ -> prompt)): Unit
        for step <- 0 until steps do
          val inputs = (0 until requests).map(r => Array(Input.token(1 + (step + r) % 24)))
          val expected = dm.evalTogether(ds.zip(inputs))
          val actual = rm.evalTogether(rs.zip(inputs))
          for r <- 0 until requests do assertBitEqual(actual(r), expected(r), s"$label step=$step lane=$r")
        val seen = replay.foreseenPasses.getOrElse(fail("missing foreseen counts"))
        assert(seen.launched >= steps - 4, clues(label, seen))
        assertEquals(seen.repeated, 0L, label)
      finally
        ds.foreach(_.close())
        rs.foreach(_.close())
    }

  for exact <- Seq(true, false); requests <- Seq(1, 2, 4) do
    test(s"steps given ahead give the same logits bit for bit (exact=$exact, requests=$requests)") {
      assume(Fixtures.hasCuda, "needs CUDA")
      RecurrentModelFile.file(delta = false, context = 64) { file =>
        checkReplay(file, s"exact=$exact, requests=$requests", requests = requests, steps = 12, exact = exact)
      }
    }

  test("steps given ahead give the same logits bit for bit across mark, rewind, fork, draft and conversation end") {
    assume(Fixtures.hasCuda, "needs CUDA")
    RecurrentModelFile.file(delta = false, context = 64) { file =>
      Using.resources(CudaBackend(exact = true, foresight = false), CudaBackend(exact = true, foresight = true)) { (direct, replay) =>
        val dm = Transformer(direct, file, maxBatch = 8)
        val rm = Transformer(replay, file, maxBatch = 8)
        Using.resources(dm.newSession(64), dm.newSession(64), rm.newSession(64), rm.newSession(64)) { (d0, d1, r0, r1) =>
          val prompt = Input.tokens(Array(1, 2, 4, 5))
          def step2(t0: Int, t1: Int, tag: String): Unit =
            val e = dm.evalTogether(Seq(d0 -> Array(Input.token(t0)), d1 -> Array(Input.token(t1))))
            val a = rm.evalTogether(Seq(r0 -> Array(Input.token(t0)), r1 -> Array(Input.token(t1))))
            assertBitEqual(a(0), e(0), s"$tag lane 0")
            assertBitEqual(a(1), e(1), s"$tag lane 1")
          def step1(ds: dm.Session, rs: rm.Session, t: Int, tag: String): Unit =
            assertBitEqual(rs.eval(Array(Input.token(t))), ds.eval(Array(Input.token(t))), tag)
          dm.evalTogether(Seq(d0 -> prompt, d1 -> prompt)): Unit
          rm.evalTogether(Seq(r0 -> prompt, r1 -> prompt)): Unit
          for i <- 0 until 6 do step2(6 + i, 10 + i, s"pair $i")
          // Conversation 1 ends; conversation 0 continues alone across fresh mark, rewind, spare mark, draft and fork.
          for i <- 0 until 5 do step1(d0, r0, 1 + i, s"alone $i")
          d0.mark(); r0.mark()
          val markPos = r0.position
          for i <- 0 until 5 do step1(d0, r0, 7 + i, s"after fresh mark $i")
          // Rewinding drops this mark, leaving its storage for the next one.
          d0.mark(); r0.mark()
          assertEquals(d0.truncate(markPos), markPos)
          assertEquals(r0.truncate(markPos), markPos)
          for i <- 0 until 5 do step1(d0, r0, 13 + i, s"after rewind $i")
          d0.mark(); r0.mark()
          for i <- 0 until 2 do step1(d0, r0, 18 + i, s"after spare mark $i")
          val draft = Input.tokens(Array(3, 4))
          val pending = r0.position + 1
          val de = dm.evalRows(Seq(d0 -> draft), _ => Sources.none, LogitRows(Seq(2), 0), None, () => (), retryable = true, decode = false, scheduled = false).head
          val re = rm.evalRows(Seq(r0 -> draft), _ => Sources.none, LogitRows(Seq(2), 0), None, () => (), retryable = true, decode = false, scheduled = false).head
          assertEquals(re.size, de.size)
          for i <- re.indices do (re(i), de(i)) match
            case (a: Array[Float], e: Array[Float]) => assertBitEqual(a, e, s"draft row $i")
            case _ => fail("expected all logits for the draft")
          assertEquals(d0.truncate(pending), pending)
          assertEquals(r0.truncate(pending), pending)
          for i <- 0 until 5 do step1(d0, r0, 20 + i, s"after draft $i")
          val prefix = prompt ++ Input.tokens((0 until (markPos - prompt.length)).map(i => if i < 6 then 6 + i else 1 + (i - 6)).toArray)
          Using.resources(dm.newSession(64), rm.newSession(64)) { (df, rf) =>
            assertEquals(Fork(dm)(d0, df, prefix ++ Input.tokens(Array(9, 10)), markPos), markPos)
            assertEquals(Fork(rm)(r0, rf, prefix ++ Input.tokens(Array(9, 10)), markPos), markPos)
            for i <- 0 until 5 do step1(df, rf, 9 + i, s"forked $i")
          }
          val seen = replay.foreseenPasses.getOrElse(fail("missing foreseen counts"))
          assert(seen.launched >= 12 && seen.repeated == 0, clues(seen))
        }
      }
    }
  }

  test("without memory for a copy of the state the steps are launched one by one, and a missed prediction keeps the state") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for (mode, leave) <- Seq("copied" -> None, "without room" -> Some(0L)) do
      val budget = DeviceBudget()
      budget.withBackend(CudaBackend(exact = true)) { gpu =>
        val state = gpu.memory(2, scallama.backend.MemorySize(64, 64))
        val cache = gpu.kvCache(scallama.backend.KvLayout.dense(16, Seq(32)))
        val initialM = Fixtures.randomVector(128, 701)
        val initialI = Fixtures.randomVector(128, 702)
        val delta = Fixtures.randomVector(128, 703)
        val dBuf = gpu.alloc(128)
        val mBuf = CudaBackend.DevBuf(state.maps, Some(128L))
        val iBuf = CudaBackend.DevBuf(state.inputs, Some(128L))
        gpu.write(dBuf, delta, 128)
        gpu.write(mBuf, initialM, 128)
        gpu.write(iBuf, initialI, 128)
        leave.foreach(budget.leave)
        try
          for step <- 0 to 4 do
            gpu.launchEarly("rec", Seq(cache -> step), () => (), Seq(state)) {
              gpu.add(mBuf, dBuf, 128)
              gpu.add(iBuf, dBuf, 128)
              if step == 4 then
                gpu.add(mBuf, dBuf, 128)
                gpu.add(iBuf, dBuf, 128)
            }
          val gotM = new Array[Float](128)
          val gotI = new Array[Float](128)
          gpu.read(mBuf, 0, gotM)
          gpu.read(iBuf, 0, gotI)
          // Steps 0..3 add once each (4), step 4 adds twice (2) -> 6 adds total.
          val expM = Array.tabulate(128)(i => initialM(i) + 6f * delta(i))
          val expI = Array.tabulate(128)(i => initialI(i) + 6f * delta(i))
          assert(Fixtures.relativeError(gotM, expM) < 1e-5, mode)
          assert(Fixtures.relativeError(gotI, expI) < 1e-5, mode)
          val expectedForeseen = if leave.isDefined then EarlyLaunches(0L, 0L) else EarlyLaunches(2L, 1L)
          assertEquals(gpu.foreseenPasses, Some(expectedForeseen), mode)
        finally budget.lift()
      }
  }
