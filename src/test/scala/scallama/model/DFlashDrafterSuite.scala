package scallama.model

import scallama.{CardSuite, Fixtures, Top}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.{CudaBackend, CudaError, DeviceBudget}
import scallama.gguf.{GgufFile, TensorInfo}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

/** Muse Glimmer's DFlash2 beside the passes of a small made-up target. `DFlashReference` says what a
  * draft has to be. It gets the target's states from one pass over the whole text.
  */
class DFlashDrafterSuite extends CardSuite, DFlashChecks:
  private val pair    = TinyDFlash()
  private val longest = pair.blockSize - 1
  private val text    = Array.tabulate(pair.context - pair.blockSize)(i => (i * 13 + i / 5 * 3) % pair.mask)
  private val other   = Array.tabulate(text.length)(i => (i * 29 + i / 7 * 11) % pair.mask)

  /** A target whose passes have at most 24 rows, with a draft for `slots` sequences beside it.
    *
    * @param within what rounding may change on its backend (`DFlashChecks`)
    */
  private final class Beside(val model: Transformer, target: GgufFile, draft: GgufFile, slots: Int, within: Double):
    private val config = DFlashConfig.from(draft, target, model.config)
    val drafter = DFlashDrafter[model.type](model, draft, config, slots, longest)
    private val known = Seq(text, other).map(tokens => tokens -> states(pair, target, config.taps, tokens)).toMap

    def session[A](run: model.Session => A): A = Using.resource(model.newSession(pair.context))(run)

    /** The next `rows` inputs of a pass over `tokens`. Those behind the first `kept` are wrong. */
    def inputs(at: Int, tokens: Array[Int], rows: Int, kept: Int): Array[Input] =
      Input.tokens(Array.tabulate(rows)(i => if i < kept then tokens(at + i) else (tokens(at + i) + 1) % pair.mask))

    /** Takes back what a pass of `rows` rows read behind its first `kept`, and shows the pass to the draft. */
    def settle(session: model.Session, tokens: Array[Int], rows: Int, kept: Int, first: Int = 0): Unit =
      val end = session.position - rows + kept
      assertEquals(session.truncate(end), end)
      drafter.follow(session, kept, None, first)

    def read(session: model.Session, tokens: Array[Int], rows: Int, kept: Int): Unit =
      session.eval(inputs(session.position, tokens, rows, kept)): Unit
      settle(session, tokens, rows, kept)

    def read(session: model.Session, tokens: Array[Int], rows: Int): Unit = read(session, tokens, rows, kept = rows)

    /** The sequences that read `text` or `other` draft together what the target's rows from `from` on give. */
    def check(sequences: Seq[(model.Session, Array[Int])], from: Int = 0): Unit =
      val seen = sequences.map(_ => ArrayBuffer.empty[Top])
      drafter.draftBatch(sequences.map((session, tokens) => drafter.Start(session, 0, tokens(session.position))), longest, None) {
        case (i, top: Top) =>
          seen(i) += top
          Some(top.indices.head)
        case (_, _: Array[Float]) => fail("the draft gives candidates, not all logits")
      }
      for ((session, tokens), top) <- sequences.zip(seen) do
        val end      = session.position
        val features = known(tokens).slice(from * pair.stateWidth, end * pair.stateWidth)
        agree(top.toSeq, DFlashReference(pair, features, tokens(end), longest).selected, s"rows $from until $end", within)

  private def beside(slots: Int, backend: => Backend = CpuBackend(), within: Double = Rounding)(run: Beside => Unit): Unit =
    pair.withFiles { (target, draft) =>
      Using.resource(backend)(b => run(Beside(Transformer(b, target, maxBatch = 24), target, draft, slots, within)))
    }

  /** Runs a test on the processor, and on the card with `--exact` and without. */
  private def everywhere(name: String, slots: Int)(run: Beside => Unit): Unit =
    test(name)(beside(slots)(run))
    for (exact, within) <- OnCard do
      test(s"$name, on the card${if exact then " with --exact" else ""}") {
        assume(Fixtures.hasCuda, "no CUDA device")
        beside(slots, CudaBackend(exact = exact), within)(run)
      }

  everywhere("a draft starts from the rows that stayed, whatever the passes were", slots = 1) { on =>
    on.session { session =>
      for rows <- Seq(24, 24, 3) do on.read(session, text, rows)
      on.check(Seq(session -> text))
      // Steps, and checks that keep all or some of their proposals.
      for (rows, kept) <- Seq(1 -> 1, 1 -> 1, 8 -> 3, 16 -> 16, 5 -> 1, 1 -> 1, 16 -> 2, 12 -> 12) do
        on.read(session, text, rows, kept)
        on.check(Seq(session -> text))
    }
  }

  everywhere("sequences in one pass are followed and drafted for together", slots = 2) { on =>
    on.session { one =>
      on.session { two =>
        for ((rows, kept), (more, stay)) <- Seq((5, 5) -> (14, 14), (10, 10) -> (8, 8), (1, 1) -> (1, 1), (6, 2) -> (9, 9), (4, 4) -> (3, 1)) do
          on.model.evalTogether(Seq(one -> on.inputs(one.position, text, rows, kept), two -> on.inputs(two.position, other, more, stay))): Unit
          on.settle(one, text, rows, kept)
          on.settle(two, other, more, stay, first = rows)
          on.check(Seq(one -> text, two -> other))
      }
    }
  }

  everywhere("a draft follows until no whole block fits the context", slots = 1) { on =>
    on.session { session =>
      val tokens = text ++ text.take(pair.blockSize)
      for _ <- 1 until pair.context / pair.blockSize do
        on.read(session, tokens, rows = pair.blockSize)
        assert(on.drafter.follows(session), "a whole block still fits")
      on.read(session, tokens, rows = pair.blockSize)
      assert(!on.drafter.follows(session), "no whole block fits")
    }
  }

  everywhere("a new sequence takes the oldest sequence's place and drafts with the other", slots = 2) { on =>
    on.session { a =>
      on.session { b =>
        on.session { c =>
          on.read(a, text, rows = pair.blockSize)
          on.read(b, other, rows = pair.blockSize)
          on.read(c, text, rows = pair.blockSize)
          assert(on.drafter.follows(b) && on.drafter.follows(c), "the two newest sequences follow")
          assert(!on.drafter.follows(a), "the oldest sequence lost its place to the new one")
          on.check(Seq(b -> other, c -> text))
        }
      }
    }
  }

  test("the draft computes its whole block at once") {
    beside(slots = 1)(on => assert(on.drafter.whole))
  }

  everywhere("a draft begins anew behind rows that it does not have", slots = 1) { on =>
    on.session { session =>
      on.read(session, text, rows = 10)
      session.eval(on.inputs(10, text, 12, 12)): Unit
      assert(!on.drafter.follows(session), "a pass that it was not shown")
      on.read(session, text, rows = 6)
      on.check(Seq(session -> text), from = 22)

      for instead <- Seq(other, text) do
        session.truncate(25): Unit
        session.eval(on.inputs(25, instead, 3, 3)): Unit
        assert(!on.drafter.follows(session), "three rows read again up to the same position, which it was not shown")
      on.read(session, text, rows = 2)
      on.check(Seq(session -> text), from = 28)

      for rows <- Seq(24, 24) do on.read(session, text, rows)
      assertEquals(session.truncate(58), 58)
      on.read(session, text, rows = 4)
      on.check(Seq(session -> text), from = 58) // 20 rows back: the ring has written over some that a row there sees
      on.read(session, text, rows = 16, kept = 8)
      on.read(session, text, rows = 3)
      on.check(Seq(session -> text), from = 58) // 8 rows back: it still has them all

      on.session { second =>
        // Of these rows the draft reads the last 19, all that a window reaches.
        on.read(second, other, rows = 24)
        on.check(Seq(second -> other))
        assert(!on.drafter.follows(session), "its place went to another sequence")
      }
      on.read(session, text, rows = 3)
      on.check(Seq(session -> text), from = 73)
    }
  }

  test("the draft gives back what it has on the card") {
    assume(Fixtures.hasCuda, "no CUDA device")
    pair.withFiles { (target, draft) =>
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        val model  = Transformer(gpu, target, maxBatch = 24)
        val config = DFlashConfig.from(draft, target, model.config)
        def used(): (Long, Long) =
          val drafter = DFlashDrafter[model.type](model, draft, config, slots = 2, longest)
          drafter.rehearse(pair.context)
          val loaded = budget.used
          assert(drafter.giveBack() && drafter.most == 0)
          (loaded, budget.used)
        // The first one also makes the operands that every later pass uses.
        val (_, before)     = used()
        val (loaded, after) = used()
        assert(loaded > before, s"$loaded bytes with the draft, $before without")
        // A table of angles for the rotation may stay.
        assert(after - before < 1024, s"${after - before} bytes stayed")
      }
    }
  }

  /** A processor that finds no memory, once it is `short`, for the products in which the draft reads the target. */
  private final class Short extends CpuBackend():
    private val reading = ArrayBuffer.empty[Weight]
    var short = false
    override def weight(t: TensorInfo): Weight =
      val loaded = super.weight(t)
      if t.name.startsWith("fc.") then reading += loaded
      loaded
    override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
      if short && products.exists((weight, _) => reading.exists(_ eq weight)) then throw CudaError("no memory", outOfMemory = true)
      super.matmul(x, n)(products*)

  for inPass <- Seq(false, true) do test(
      s"a draft that gave its memory back${if inPass then " in the middle of a pass" else ""} proposes nothing, and the target answers as without a draft") {
    val scarce = Short()
    beside(slots = 1, scarce) { on =>
      pair.withFiles { (target, _) =>
        Using.resource(CpuBackend()) { cpu =>
          val plain = Transformer(cpu, target, maxBatch = 24)
          Using.resource(plain.newSession(pair.context)) { alone =>
            on.session { session =>
              def same(rows: Int): Unit =
                val next = on.inputs(session.position, text, rows, rows)
                assertEquals(session.eval(next).toSeq, alone.eval(next).toSeq)
                on.settle(session, text, rows, rows)
              same(20)
              assert(on.drafter.follows(session) && on.drafter.most == longest)
              if inPass then scarce.short = true
              else assert(on.drafter.giveBack() && !on.drafter.giveBack(), "it gives its memory back once")
              same(7)
              assert(!on.drafter.follows(session) && on.drafter.most == 0)
            }
          }
        }
      }
    }
  }
