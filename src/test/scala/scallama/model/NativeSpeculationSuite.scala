package scallama.model

import scallama.Top
import scallama.backend.CpuBackend
import scallama.sampling.{Distribution, Sampler, SamplingParams}
import scala.collection.mutable
import scala.util.Random

class NativeSpeculationSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  private case class Step(token: Int, hidden: Vector[Float])

  /** On a separate transformer so the reference cannot overwrite the verifier's hidden rows. */
  private def trace(model: Transformer, prompt: Array[Int], length: Int): Vector[Step] =
    val session = model.newSession(context)
    def step(logits: Array[Float]) = Step(Top.of(logits, 1).indices(0), session.lastState.toVector)
    Iterator.iterate(step(session.eval(Input.tokens(prompt))))(s => step(session.eval(Array(Input.token(s.token))))).take(length).toVector

  for dense <- Seq(false, true) do
    test(s"greedy bursts retain the exact hidden row and KV after a rejection (dense cache = $dense)") {
      // The decision setting retains the whole KV. The ordinary sliding cache has a one-row
      // rewind horizon here. Both verifiers must collect rows across several one-row passes.
      modelFile(51, decision = dense) { file =>
        val model = Transformer(CpuBackend(), file, maxBatch = 1, longPasses = Some(false))
        val session = model.newSession(context)
        val prompt = tokens(12, 1)
        val expected = trace(Transformer(CpuBackend(), file, maxBatch = context), prompt, 15)
        val seeds = mutable.ArrayBuffer.empty[(Int, Int)]
        val assistant = new NativeDraft:
          private var base = 0
          private var offset = 0
          private var pending = 0
          def seed(row: Int): Unit =
            base = session.position - prompt.length
            offset = 0
            pending = expected(base).token
            seeds += ((base, row))
            assertEquals(model.stateOf(row).toVector, expected(base).hidden)
          def logits(token: Int): Array[Float] = fail("greedy with confidence disabled needs only the top token")
          override def top(token: Int, k: Int): Top =
            assertEquals(k, 1)
            assertEquals(session.position, prompt.length + base)
            assertEquals(token, pending)
            offset += 1
            val correct = expected(base + offset).token
            pending = if base == 6 && offset == 3 then (correct + 1) % vocab else correct
            Top(Array(pending), Array(1f))

        val stats = SpeculativeGenerator.Stats()
        val out = NativeSpeculation.tokens(session, assistant, prompt, Sampler(SamplingParams.Greedy), 15, Set.empty, 5, 0.0, stats)
        assertEquals(out.next(), expected.head.token)
        assert(seeds.isEmpty)
        assertEquals(out.toVector, expected.tail.map(_.token))
        assertEquals(seeds.toList, List(0 -> 0, 6 -> 5, 9 -> (if dense then 2 else 0)))
        assertEquals((stats.drafted, stats.accepted), (15, 12))
        val committed = Input.tokens(prompt ++ expected.map(_.token))
        assertEquals(session.position, committed.length)
        assertEquals(session.commonPrefix(committed), committed.length)
      }
    }

  test("a cancelled burst can be followed by a different prompt, including at the context limit") {
    modelFile(72) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = 1)
      val plain = Transformer(CpuBackend(), file, maxBatch = context)
      val prompt = tokens(9, 4)
      val expected = trace(plain, prompt, 8)
      val session = model.newSession(prompt.length + 8)
      val stats = SpeculativeGenerator.Stats()
      val ahead = new NativeDraft:
        private var index = 0
        def seed(row: Int): Unit = index = session.position - prompt.length
        def logits(token: Int): Array[Float] =
          index += 1
          Array.tabulate(vocab)(id => if id == expected(index).token then 1f else 0f)
      val stream = NativeSpeculation.tokens(session, ahead, prompt, Sampler(SamplingParams.Greedy), 20, Set.empty, 5, 0.0, stats)
      assertEquals(stream.take(2).toVector, expected.take(2).map(_.token))
      assertEquals((stats.drafted, stats.accepted), (5, 5))
      assertEquals(session.position, prompt.length + 6)

      val branch = prompt ++ expected.take(2).map(_.token) :+ ((expected(2).token + 1) % vocab)
      val room = session.contextSize - branch.length
      val continuation = trace(plain, branch, room).map(_.token)
      val gated = new NativeDraft:
        def seed(row: Int): Unit = assertEquals(row, 0)
        def logits(token: Int): Array[Float] = Array.fill(vocab)(0f)
        override def top(token: Int, k: Int): Top = fail("a raw confidence threshold needs dense scores")
      for (request, limit, count) <- Seq((branch, 20, room), (branch, 1, 1), (branch, 0, 0), (branch ++ continuation, 20, 0)) do
        val counts = SpeculativeGenerator.Stats()
        val out = NativeSpeculation.tokens(session, gated, request, Sampler(SamplingParams.Greedy), limit, Set.empty, 7, 0.7, counts)
        assertEquals(out.toVector, continuation.take(count))
        assertEquals((counts.drafted, counts.accepted), (0, 0))
    }
  }

  test("a pass asked after several inputs of some sequences gives each what it gets alone, and their states") {
    modelFile(33) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      val plain = Transformer(CpuBackend(), file, maxBatch = context)
      val prompts = Seq(tokens(9, 1), tokens(5, 3), tokens(12, 6))
      val more    = Seq(tokens(4, 2), tokens(1, 5), tokens(3, 8))
      val asked   = Seq(4, 1, 2)
      // Each sequence alone: the logits behind its last inputs and the states they were made from.
      val expected = prompts.lazyZip(more).lazyZip(asked).map { (prompt, next, n) =>
        val session = plain.newSession(context)
        session.eval(Input.tokens(prompt)): Unit
        val rows = session.evalEach(next).takeRight(n).map(_.toVector)
        (rows, (next.length - n until next.length).map(plain.stateOf(_).toVector))
      }
      for k <- Seq(None, Some(3)) do
        val sessions = prompts.map { prompt =>
          val session = model.newSession(context)
          session.eval(Input.tokens(prompt)): Unit
          session
        }
        val got = model.evalTogetherEach(sessions.zip(more.map(Input.tokens)), Sources.none, asked, k, () => ())
        assertEquals(got.map(_.length), asked)
        assertEquals(sessions.map(_.extraLogitRows), asked.map(n => if k.isEmpty then n - 1 else 0))
        for (rows, (logits, _)) <- got.zip(expected); (row, all) <- rows.zip(logits) do row match
          case dense: Array[Float] => assertEquals(dense.toVector, all)
          case top: Top =>
            assertEquals(top.indices.toVector, Top.of(all.toArray, 3).indices.toVector)
            assertEquals(top.values.toVector, Top.of(all.toArray, 3).values.toVector)
        assertEquals((0 until asked.sum).map(model.stateOf(_).toVector), expected.flatMap(_(1)))
        assertEquals(sessions.map(_.position), prompts.lazyZip(more).map(_.length + _.length))
      val session = model.newSession(context)
      val _ = intercept[IllegalArgumentException](model.evalTogetherEach(Seq(session -> Input.tokens(tokens(3, 1))), Sources.none, Seq(4), None, () => ()))
    }
  }

  /** Inverse CDF for either a normalized law or unnormalized positive excess. */
  private def draw(rng: Random, ids: Array[Int], masses: Array[Double]): Int =
    val end = masses.scanLeft(0.0)(_ + _).tail
    val r = rng.nextDouble() * end.last
    ids(end.indexWhere(_ > r))

  test("sampled proposals, residual corrections and bonuses follow the scalar target, including stop tokens") {
    modelFile(19) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = 2)
      val session = model.newSession(context)
      val plain = Transformer(CpuBackend(), file, maxBatch = context)
      val prompt = tokens(4, 2)
      val cache = mutable.Map.empty[List[Int], Array[Float]]
      def scores(after: Int*): Array[Float] = cache.getOrElseUpdate(after.toList,
        plain.newSession(context).eval(Input.tokens(prompt ++ after)))
      for (k, minP) <- Seq((3, 0f), (0, 0f), (3, 0.3f), (0, 0.3f)) do
        val params = SamplingParams(temperature = 1.2f, topK = k, topP = 0.94f, minP = minP)
        val law = Sampler(params)
        val seeds = Random(71)
        val verdicts = mutable.Set.empty[Boolean]
        for trial <- 0 until 32 do
          val seed = seeds.nextLong()
          val rng = Sampler.random(Some(seed))
          def sample(p: Distribution): Int = draw(rng, p.tokens, p.probs)
          val first = sample(law.distribution(scores()))
          val logits = scores(first)
          val p = law.distribution(logits)
          val order = Top.of(logits, vocab).indices
          val assistantScores = Array.fill(vocab)(-1.5f)
          assistantScores(order.last) = 2f
          assistantScores(order.head) = 1.5f
          assistantScores(order(1)) = 0.4f
          val q = law.distribution(assistantScores)
          for kept <- Seq(p, q) do assert(kept.probs.min >= minP * kept.probs.max, s"k=$k min_p=$minP trial=$trial")
          val candidate = sample(q)
          val accepted = rng.nextDouble() < Math.min(1.0, p.prob(candidate) / q.prob(candidate))
          verdicts += accepted
          val expected = if accepted then
            Vector(first, candidate, sample(law.distribution(scores(first, candidate))))
          else
            val excess = p.tokens.map(t => Math.max(0.0, p.prob(t) - q.prob(t)))
            Vector(first, draw(rng, p.tokens, excess))

          val draft = new NativeDraft:
            def seed(row: Int): Unit = assertEquals(row, 0)
            def logits(token: Int): Array[Float] =
              assertEquals(token, first)
              assistantScores
          for stop <- Seq(Set.empty[Int], Set(expected.last), Set(candidate)); includeStop <- Seq(false, true) do
            val stats = SpeculativeGenerator.Stats()
            val sampler = Sampler(params.copy(seed = Some(seed)))
            val out = NativeSpeculation.tokens(session, draft, prompt, sampler, expected.length, stop, 1, 0.0, stats, includeStop)
            val visible = expected.takeWhile(t => !stop(t))
            val sampled = expected.lift(visible.length).filter(_ => includeStop)
            assertEquals(out.toVector, visible ++ sampled, s"k=$k min_p=$minP trial=$trial stop=$stop")
            val drafted = if stop(first) then 0 else 1
            assertEquals((stats.drafted, stats.accepted), (drafted, if accepted then drafted else 0))
            val prefix = Input.tokens(prompt ++ visible)
            assert(session.position <= prefix.length)
            assertEquals(session.commonPrefix(prefix), session.position)
        assertEquals(verdicts.toSet, Set(false, true))
    }
  }
