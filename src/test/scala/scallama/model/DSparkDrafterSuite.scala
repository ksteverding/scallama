package scallama.model

import scallama.{CardSuite, Fixtures, Inkling2Fixtures, Top}
import scallama.backend.{Backend, CheckingCpu, GrownKv, KvLayout}
import scallama.cuda.{CudaError, DeviceBudget}
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.inkling2.{Inkling2Ops, Inkling2Weights}
import java.nio.file.Path
import scala.collection.mutable.ArrayBuffer
import scala.concurrent.duration.DurationInt
import scala.util.Using

/** Inkling 2 Mini's `DSparkDrafter` wired to real `Inkling2Fixtures.tiny` passes, checked against
  * `DSparkReference` using independent ground-truth taps from `Inkling2Visit`.
  */
class DSparkDrafterSuite extends CardSuite, DSparkChecks:
  // The first run on a card can also compile the kernels.
  override val cardLimit = 2.minutes

  private val pair    = TinyDSpark()
  private val longest = pair.blockSize - 1
  private val text    = Array.tabulate(pair.context - pair.blockSize)(i => (i * 13 + i / 5 * 3 + 7) % pair.vocab)
  private val other   = Array.tabulate(text.length)(i => (i * 29 + i / 7 * 11 + 3) % pair.vocab)

  private lazy val targetWeights: Inkling2Weights = Inkling2Fixtures.withTiny((_, w) => w)

  // At visit 14, row 42 the tiny target picks its second expert by 8.20e-5. Rounding
  // prompt products switched expert 1 to 7 and moved a logit by 0.158 in the CPU replay.
  // Use the same fixed expert choices as LoopPassCudaSuite for this fast comparison.
  private def promptTarget(fast: Boolean): Path =
    if fast then Inkling2Fixtures.decided else Inkling2Fixtures.tiny

  private def weights(target: GgufFile): Inkling2Weights =
    Inkling2Weights.load(target, targetWeights.config).fold(fail(_), identity)

  test("rounding the prompt products can change a target expert before the draft reads its taps") {
    import DSparkReference.Precision
    // The same retained prefix as the multipart test, through its 8-row check that keeps 6.
    val cuts = Seq(10, 21, 26, 27, 28, 31, 36, 38)
    val ids = text.take(44)
    for fast <- Seq(false, true) do
      Using.resource(GgufFile.open(promptTarget(fast))) { target =>
        val w = weights(target)
        def first(features: Array[Float], precision: Precision): Array[Double] =
          DSparkReference(pair, w, features, text(ids.length), length = 4,
            choose = (_, _) => None, precision = precision).logits.head
        val expected = first(targetTaps(w, pair.targetLayers, ids), Precision.Full)
        val limit = OnCard.toMap.apply(false) * expected.map(_.abs).max.max(1.0)

        case class Result(experts: Vector[Set[Int]], kv: Array[Double], logits: Array[Double]):
          def difference(a: Array[Double], b: Array[Double]): Double = a.indices.map(i => (a(i) - b(i)).abs).max
          def kvError: Double = difference(kv, expected)
          def error: Double = difference(logits, expected)
        def replay(products: Boolean, pieces: Seq[Int] = cuts): Result =
          Using.resource(DSparkRounding(roundProducts = products)) { cpu =>
            val visits = LoopPassChecks[cpu.type](cpu, target).visits(Seq(ids), pieces).head
            val features = ids.indices.flatMap { row =>
              pair.targetLayers.flatMap { i =>
                val tap = visits(i - 1).slice(row * pair.dim, (row + 1) * pair.dim)
                if i == visits.size then Inkling2Ops.rmsNorm(tap, Some(w.outputNorm), w.config.rmsEps)
                else tap
              }
            }.toArray
            Result(cpu.choices(14, visits.size), first(features, Precision.HalfKv), first(features, Precision.HalfAttention))
          }

        val cache = replay(products = false)
        val both  = replay(products = true)
        val whole = replay(products = true, pieces = Nil)
        val split = both.difference(both.logits, whole.logits)
        val changed = ids.indices.filter(i => cache.experts(i) != both.experts(i))
        println(s"DSpark fixed experts=$fast, visit 14 row 42: ${cache.experts(42)} -> ${both.experts(42)}, " +
          s"max logit error with half KV ${cache.kvError}, with half attention ${cache.error}, with prompt products too ${both.error}, split vs whole $split, limit $limit")
        assert(cache.kvError <= limit)
        assert(cache.error <= limit)
        if fast then
          assert(both.error <= limit, s"fast products changed the logits by ${both.error}, limit $limit")
          assert(split <= limit)
          assertEquals(changed.toList, Nil)
        else
          assertEquals(changed.toList, List(42))
          assert(both.error > limit)
          assert(split > limit)
      }
  }

  private final class Beside(val model: Transformer, target: GgufFile, draft: GgufFile, made: TinyDSpark, within: Double,
      initialPositions: Int = SessionCache.First):
    private val config = DSparkConfig.from(draft, target, model.config)
    val drafter = DSparkDrafter[model.type](model, draft, config, longest, made.context, initialPositions)
    private val reference = weights(target)
    private val known = Seq(text, other).map(toks => toks -> targetTaps(reference, config.taps, toks)).toMap

    def session[A](run: model.Session => A): A = Using.resource(model.newSession(made.context))(run)

    /** The next `rows` inputs over `tokens`, with rows from `kept` on altered to force rejection. */
    def inputs(at: Int, tokens: Array[Int], rows: Int, kept: Int): Array[Input] =
      Input.tokens(Array.tabulate(rows)(i => if i < kept then tokens(at + i) else (tokens(at + i) + 1) % made.vocab))

    def read(session: model.Session, tokens: Array[Int], rows: Int, kept: Int): Unit =
      val start = session.position
      val batch = inputs(start, tokens, rows, kept)
      if rows > kept then
        // Speculative checking pass: CheckStates keeps 2 checkpoints; replay any accepted tokens past the checkpoint.
        model.evalTogetherEach(Seq(session -> batch), Sources.none, Seq(rows), None, () => ()): Unit
        val retained = session.truncate(start + kept) - start
        assert(retained >= 1 && retained <= kept, s"retained=$retained for kept=$kept")
        drafter.follow(session, retained, None)
        val replay = kept - retained
        if replay > 0 then
          session.eval(Input.tokens(tokens.slice(start + retained, start + kept))): Unit
          drafter.follow(session, replay, None)
      else
        session.eval(batch): Unit
        drafter.follow(session, kept, None)

    def read(session: model.Session, tokens: Array[Int], rows: Int): Unit = read(session, tokens, rows, kept = rows)

    def check(session: model.Session, tokens: Array[Int], length: Int = longest, from: Int = 0): Unit =
      val logits = ArrayBuffer.empty[Array[Float]]
      val picked = ArrayBuffer.empty[Int]
      drafter.draftBatch(Seq(drafter.Start(session, 0, tokens(session.position))), length, None) {
        case (_, row: Array[Float]) =>
          logits += row
          val tok = scallama.argMax(row)
          picked += tok
          Some(tok)
        case (_, _: Top) => fail("expected full logits when k is None")
      }
      val end      = session.position
      val features = known(tokens).slice(from * made.stateWidth, end * made.stateWidth)
      val expected = DSparkReference(made, reference, features, tokens(end), length,
        choose = if within <= PublishedRounding then (_, row) => Some(DSparkReference.argmax(row)) else (i, _) => picked.lift(i))
      assertEquals(logits.length, length)
      for (got, want, i) <- logits.zip(expected.logits).zipWithIndex.map { case ((a, b), i) => (a, b, i) } do
        near(got, want, s"rows $from..$end, length $length, step $i", within)
      if within <= PublishedRounding then
        assertEquals(picked.toVector, expected.tokens, s"rows $from..$end, length $length")

  private def beside(made: TinyDSpark = pair, backend: => Backend = CheckingCpu(), within: Double = Rounding,
      initialPositions: Int = SessionCache.First, path: Path = Inkling2Fixtures.tiny)(run: Beside => Unit): Unit =
    made.draft.withFile { draft =>
      Using.resources(GgufFile.open(path), backend) { (target, b) =>
        run(Beside(Transformer(b, target, maxBatch = 16), target, draft, made, within, initialPositions))
      }
    }

  private def everywhere(name: String, fastTarget: => Path = Inkling2Fixtures.tiny)(run: Beside => Unit): Unit =
    test(name)(beside()(run))
    for (exact, within) <- OnCard do
      test(s"$name, on the card${if exact then " with --exact" else ""}") {
        assume(Fixtures.hasCuda, "no CUDA device")
        beside(backend = openCard(targetWeights, exact), within = within, path = if exact then Inkling2Fixtures.tiny else fastTarget)(run)
      }

  everywhere("a prompt in several parts, window wrap and rejected proposals match the Double reference",
      fastTarget = promptTarget(fast = true)) { on =>
    on.session { session =>
      // Prompt in 3 parts (crossing preceding = 12 and ring capacity = 20)
      for rows <- Seq(10, 11, 5) do on.read(session, text, rows)
      on.check(session, text, length = 4)
      on.check(session, text, length = longest)
      // Mix of single steps, full acceptance, partial acceptance, and complete rejection (kept = 1)
      for (rows, kept) <- Seq(1 -> 1, 5 -> 1, 5 -> 3, 5 -> 5, 8 -> 2, 8 -> 6, 8 -> 8, 4 -> 1) do
        on.read(session, text, rows, kept)
        on.check(session, text, length = 4)
        on.check(session, text, length = longest)
    }
  }

  everywhere("plain steps through two windows share their projections before a draft", fastTarget = Inkling2Fixtures.decided) { on =>
    on.session { session =>
      on.read(session, text, 8)
      for _ <- 1 to 21 do on.read(session, text, 1)
      on.check(session, text, length = 4)
      for _ <- 1 to 3 do on.read(session, text, 1)
      on.read(session, text, 4)
      on.check(session, text)
    }
  }

  test("taps at loop pass-restart visits capture the prelude state entering coreStart") {
    // coreStart=2, coreEnd=6, nPasses=3 -> visits 2, 6, 10 all enter coreStart with the prelude output.
    val restartPair = pair.copy(targetLayers = Vector(2, 6, 10, 16))
    beside(restartPair) { on =>
      on.session { session =>
        for rows <- Seq(12, 10) do on.read(session, text, rows)
        on.check(session, text, length = 4)
        on.read(session, text, rows = 5, kept = 3)
        on.check(session, text, length = longest)
      }
    }
  }

  test("every rejection point rewinds recurrent state and keeps target logits and later drafts exact") {
    beside() { on =>
      pair.withFiles { (target, _) =>
        Using.resource(CheckingCpu()) { plainCpu =>
          val plain = Transformer(plainCpu, target, maxBatch = 16)
          for (checkRows, kept) <- Seq(5 -> 1, 5 -> 2, 5 -> 3, 5 -> 4, 8 -> 1, 8 -> 4, 8 -> 7) do
            on.session { session =>
              Using.resource(plain.newSession(pair.context)) { ref =>
                val prefix = 16
                on.read(session, text, rows = 16)
                ref.eval(Input.tokens(text.take(prefix))): Unit
                on.read(session, text, rows = checkRows, kept = kept)
                ref.eval(Input.tokens(text.slice(prefix, prefix + kept))): Unit
                on.check(session, text, length = 4)
                val nextTok = Input.tokens(Array(text(prefix + kept)))
                val got  = session.eval(nextTok)
                val want = ref.eval(nextTok)
                near(got, want.map(_.toDouble), s"after checkRows=$checkRows kept=$kept", within = 1e-5)
              }
            }
        }
      }
    }
  }

  everywhere("a draft follows until no whole block fits the context") { on =>
    on.session { session =>
      val tokens = text ++ text.take(pair.blockSize)
      for _ <- 1 until pair.context / pair.blockSize do
        on.read(session, tokens, rows = pair.blockSize)
        assert(on.drafter.follows(session), "a whole block still fits")
      on.read(session, tokens, rows = pair.blockSize)
      assert(!on.drafter.follows(session), "no whole block fits")
    }
  }

  everywhere("a draft begins anew behind unshown passes, deep truncations and session switches") { on =>
    on.session { session =>
      on.read(session, text, rows = 10)
      session.eval(on.inputs(10, text, 6, 6)): Unit
      assert(!on.drafter.follows(session), "unshown pass invalidates draft history")
      on.read(session, text, rows = 6)
      on.check(session, text, from = 16)

      // Mark at 24, then advance past ring capacity so truncating back to 24 loses windowed history.
      on.read(session, text, rows = 2)
      assertEquals(session.position, 24)
      session.mark()
      for rows <- Seq(16, 12) do on.read(session, text, rows)
      assertEquals(session.truncate(24), 24)
      on.read(session, text, rows = 4)
      on.check(session, text, from = 24)

      on.session { second =>
        on.read(second, other, rows = 15)
        on.check(second, other)
        assert(!on.drafter.follows(session), "second session took the single draft cache")
      }
      on.read(session, text, rows = 3)
      on.check(session, text, from = 28)
    }
  }

  test("multi-sequence passes skip the reader without touching single-sequence taps") {
    beside() { on =>
      on.session { one =>
        on.session { two =>
          on.read(one, text, rows = 14)
          assert(on.drafter.follows(one))
          // A multi-sequence pass runs both sequences together; LayerPass skips singleSequenceOnly readers.
          on.model.evalTogether(Seq(one -> Input.tokens(Array(text(14))), two -> Input.tokens(other.take(4)))): Unit
          // `one` advanced without being shown, so it cannot follow until the next solo pass.
          assert(!on.drafter.follows(one))
          on.read(one, text, rows = 3)
          on.check(one, text, from = 15)

          // Verify directly that a singleSequenceOnly LayerReader gets zero callbacks on multi-sequence passes.
          var calls = 0
          on.model.layerPass.showLayers(Some(new LayerReader:
            override def singleSequenceOnly: Boolean = true
            override def before(layer: Int, rows: Int): Unit = calls += 1
            override def after(layer: Int, rows: Int): Unit  = calls += 1
            override def giveBack(): Boolean = false
          ))
          on.model.evalTogether(Seq(one -> Input.tokens(Array(text(18))), two -> Input.tokens(Array(other(4))))): Unit
          assertEquals(calls, 0, "multi-sequence pass must not invoke singleSequenceOnly LayerReader")
          one.eval(Input.tokens(Array(text(19)))): Unit
          assert(calls > 0, "single-sequence pass invokes singleSequenceOnly LayerReader")
        }
      }
    }
  }

  test("the draft works alone and computes its whole block at once") {
    beside() { on =>
      assert(on.drafter.alone)
      assert(on.drafter.whole)
      assert(on.drafter.singleSequenceOnly)
      assert(on.drafter.takesMedia)
    }
  }

  test("the single draft cache starts small and grows on demand across window wraps") {
    beside(initialPositions = 16) { on =>
      on.session { session =>
        // 10 stays within 16; 10+11=21 grows 16 -> 32 (and expands ring 16 -> 20);
        // further checks grow 32 -> 64 across multiple ring wraps.
        on.read(session, text, rows = 10)
        on.check(session, text, length = 4)
        on.read(session, text, rows = 11)
        on.check(session, text, length = longest)
        for (rows, kept) <- Seq(8 -> 4, 8 -> 6, 8 -> 8, 5 -> 2, 8 -> 7) do
          on.read(session, text, rows, kept)
          on.check(session, text, length = 4)
          on.check(session, text, length = longest)
      }
    }
  }

  test("failing to grow the draft cache releases the drafter cleanly and leaves the target intact") {
    val noGrow = new CheckingCpu():
      override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] = GrownKv(cache, None)
    beside(backend = noGrow, initialPositions = 16) { on =>
      pair.withFiles { (target, _) =>
        Using.resource(CheckingCpu()) { plainCpu =>
          val plain = Transformer(plainCpu, target, maxBatch = 16)
          Using.resource(plain.newSession(pair.context)) { ref =>
            on.session { session =>
              on.read(session, text, rows = 10)
              ref.eval(Input.tokens(text.take(10))): Unit
              assert(on.drafter.follows(session) && on.drafter.most == longest)
              // Advancing past 16 tries to grow the draft cache, fails, and releases the drafter.
              val next = Input.tokens(text.slice(10, 20))
              assertEquals(session.eval(next).toSeq, ref.eval(next).toSeq)
              on.drafter.follow(session, kept = 10, None)
              assert(!on.drafter.follows(session) && on.drafter.most == 0)
              val more = Input.tokens(text.slice(20, 24))
              assertEquals(session.eval(more).toSeq, ref.eval(more).toSeq)
            }
          }
        }
      }
    }
  }

  test("the draft gives back what it has on the card") {
    assume(Fixtures.hasCuda, "no CUDA device")
    pair.withFiles { (target, draft) =>
      val budget = DeviceBudget()
      budget.withBackend(openCard(targetWeights, exact = false)) { gpu =>
        val model  = Transformer(gpu, target, maxBatch = 16)
        val config = DSparkConfig.from(draft, target, model.config)
        def used(): (Long, Long) =
          val drafter = DSparkDrafter[model.type](model, draft, config, longest, pair.context)
          drafter.rehearse(pair.context)
          val loaded = budget.used
          assert(drafter.giveBack() && drafter.most == 0)
          (loaded, budget.used)
        val (_, before)     = used()
        val (loaded, after) = used()
        assert(loaded > before, s"$loaded bytes with the draft, $before without")
        assert(after - before < 1024, s"${after - before} bytes stayed")
      }
    }
  }

  /** A processor backend that fails with OOM when the draft's `takeAfter` normalizes `output_norm`. */
  private final class Short extends CheckingCpu():
    var short = false
    private var outNorm: Option[Weight] = None
    override def weight(t: TensorInfo): Weight =
      val loaded = super.weight(t)
      if t.name == "output_norm.weight" && outNorm.isEmpty then outNorm = Some(loaded)
      loaded
    override def rmsNorm(x: Buf, w: Weight, n: Int, dim: Int, eps: Float, out: Buf, first: Int): Unit =
      if short && outNorm.exists(_ eq w) && (out ne x) then throw CudaError("no memory", outOfMemory = true)
      super.rmsNorm(x, w, n, dim, eps, out, first)

  for inPass <- Seq(false, true) do
    test(s"giving memory back${if inPass then " in the middle of a pass" else ""} leaves target answers unchanged") {
      val scarce = Short()
      beside(backend = scarce) { on =>
        pair.withFiles { (target, _) =>
          Using.resource(CheckingCpu()) { plainCpu =>
            val plain = Transformer(plainCpu, target, maxBatch = 16)
            Using.resource(plain.newSession(pair.context)) { ref =>
              on.session { session =>
                def same(rows: Int): Unit =
                  val next = on.inputs(session.position, text, rows, rows)
                  assertEquals(session.eval(next).toSeq, ref.eval(next).toSeq)
                  on.drafter.follow(session, rows, None)
                same(14)
                assert(on.drafter.follows(session) && on.drafter.most == longest)
                if inPass then scarce.short = true
                else assert(on.drafter.giveBack() && !on.drafter.giveBack(), "it gives its memory back once")
                same(5)
                assert(!on.drafter.follows(session) && on.drafter.most == 0)
              }
            }
          }
        }
      }
    }
