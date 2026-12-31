package scallama.model

import scallama.Top
import scallama.backend.{CpuBackend, KvLayout, KvLost}
import scallama.gguf.GgufFile
import scala.collection.mutable.ArrayBuffer
import scala.util.{Random, Using}

/** A small model that drafts for several sequences. Each draft has to be the one the small model gives
  * when it reads the whole text of that sequence at once, alone.
  */
class DraftModelSuite extends munit.FunSuite:
  import SlidingWindowFixture.{modelFile, tokens, vocab}

  private val Longest = 4
  // The rows of a batch. A draft begins with at most as many that the small model has not read yet.
  private val Batch   = 32

  /** The small model's backend. It counts the passes that read along, and can lose a cache in one. */
  private final class Reading extends CpuBackend():
    var along = 0
    var loses = false
    var sessions = 0
    var released = 0
    override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
      if loses then throw KvLost("lost", IllegalStateException("grow failed"))
      if k == 1 then along += 1
      super.top(x, n, width, k)
    override def kvCache(layout: KvLayout): KvCache =
      sessions += 1
      super.kvCache(layout)
    override def releaseKv(cache: KvCache): Unit =
      released += 1
      super.releaseKv(cache)

  private final class Beside(val model: Transformer, small: GgufFile, slots: Int, context: Int, sure: Double):
    val reading = Reading()
    val drafter = DraftModel[model.type](model, Transformer(reading, small, maxBatch = Batch), slots, Longest, sure = sure)
    private val alone = Transformer(CpuBackend(), small, maxBatch = Batch)

    def session[A](run: model.Session => A): A = Using.resource(model.newSession(context))(run)

    /** A pass over `inputs`, of which the first `kept` stay. */
    def read(session: model.Session, inputs: Array[Int], kept: Int): Unit =
      session.eval(Input.tokens(inputs)): Unit
      assertEquals(session.truncate(session.position - inputs.length + kept), session.position)
      drafter.follow(session, kept, None)

    /** Reads a prompt as the scheduler does, in passes of at most `Batch` rows. */
    def prompt(session: model.Session, inputs: Array[Int]): Unit = inputs.grouped(Batch).foreach(part => read(session, part, part.length))

    /** Drafts for all `sequences` together, each from the token after it. */
    def check(sequences: (model.Session, Int)*): Unit = drafts(sequences*): Unit

    /** The same, and returns what was drafted. */
    def drafts(sequences: (model.Session, Int)*): Seq[Array[Int]] =
      assert(sequences.forall((session, _) => drafter.follows(session)))
      val seen = sequences.map(_ => ArrayBuffer.empty[Seq[Float]])
      drafter.draftBatch(sequences.map((session, first) => drafter.Start(session, 0, first)), Longest, None) {
        case (i, row: Array[Float]) =>
          seen(i) += row.toSeq
          Some(row.indexOf(row.max))
        case (_, _: Top) => fail("all logits were asked for")
      }
      for ((session, first), rows) <- sequences.zip(seen) yield
        val text = Array.tabulate(session.position)(session.history(_)) :+ Input.token(first)
        Using.resource(alone.newSession(context)) { own =>
          var next = text
          for (row, place) <- rows.zipWithIndex do
            val expected = own.eval(next).toSeq
            assertEquals(row, expected, s"token $place behind ${session.position} rows")
            next = Input.tokens(Array(expected.indexOf(expected.max)))
        }
        assertEquals(rows.length, Longest)
        rows.map(row => row.indexOf(row.max)).toArray

  private def beside(slots: Int, everywhere: Boolean = true, trained: Int = 512, context: Int = 512, sure: Double = 0)(run: Beside => Unit): Unit =
    modelFile(33, everywhere = true, trained = 512) { target =>
      modelFile(55, everywhere = everywhere, trained = trained) { small =>
        run(Beside(Transformer(CpuBackend(), target, maxBatch = Batch), small, slots, context, sure))
      }
    }

  test("drafts for sequences of unequal lengths go on from what the target kept") {
    beside(slots = 3) { on =>
      on.session { a => on.session { b => on.session { c =>
        val sequences = Seq(a, b, c)
        for (session, length) <- sequences.zip(Seq(1, 27, 90)) do on.prompt(session, tokens(length, seed = length))
        val random = Random(3)
        for round <- 0 until 12 do
          // Some rounds draft for a part of the sequences. The others take a plain step.
          val drafting = sequences.filter(_ => round % 3 == 0 || random.nextBoolean())
          val first    = random.nextInt(vocab)
          val drafts   = if drafting.isEmpty then Nil else on.drafts(drafting.map(_ -> first)*)
          for session <- sequences do
            val inputs = drafting.indexWhere(_ eq session) match
              case -1 => Array(first)
              case i  => first +: drafts(i)
            on.read(session, inputs, kept = 1 + random.nextInt(inputs.length))
        on.check(sequences.map(_ -> 5)*)
      } } }
    }
  }

  test("a slot goes on with another text, and with rows that no pass showed") {
    beside(slots = 2) { on =>
      on.session { session =>
        on.prompt(session, tokens(20, seed = 1))
        on.check(session -> 2)
        // The next request shares the first 6 tokens.
        assertEquals(session.truncate(6), 6)
        on.prompt(session, tokens(9, seed = 4))
        on.check(session -> 3)
        // Something else reads on the slot in between, and the draft model is not shown it.
        assertEquals(session.truncate(4), 4)
        session.eval(Input.tokens(tokens(8, seed = 9))): Unit
        on.read(session, tokens(3, seed = 2), kept = 3)
        assertEquals(session.position, 15)
        on.check(session -> 6)
      }
    }
  }

  test("a small model with a window begins anew where it cannot go back") {
    beside(slots = 1, everywhere = false) { on =>
      on.session { session =>
        on.prompt(session, tokens(60, seed = 1))
        on.check(session -> 2)
        assertEquals(session.truncate(20), 20)
        on.read(session, tokens(2, seed = 5), kept = 2)
        on.check(session -> 1)
      }
    }
  }

  test("a long text that nobody showed is read in pieces") {
    beside(slots = 1) { on =>
      on.session { session =>
        tokens(300, seed = 1).grouped(Batch).foreach(part => session.eval(Input.tokens(part)): Unit)
        on.read(session, Array(1), kept = 1)
        assert(!on.drafter.follows(session))
        // It has read 256 rows, in passes of four batches. The other 45 follow the next pass.
        assertEquals(on.reading.along, 2)
        on.read(session, Array(2), kept = 1)
        on.check(session -> 3)
      }
    }
  }

  test("nothing of another client's text is used") {
    beside(slots = 1) { on =>
      on.session { session =>
        val text = tokens(Batch + 8, seed = 1)
        def passes(salt: String): Int =
          val before = on.reading.along
          session.truncate(0): Unit
          session.history.cacheSalt = salt
          on.prompt(session, text)
          on.check(session -> 1)
          on.reading.along - before
        assertEquals(Seq("a", "a", "b").map(passes), Seq(1, 0, 1))
      }
    }
  }

  test("a sequence that is given up gives its place to the next") {
    beside(slots = 1) { on =>
      for seed <- 1 to 3 do on.session { session =>
        on.prompt(session, tokens(12, seed))
        on.check(session -> seed)
      }
    }
  }

  test("there is no draft where the small model's context ends") {
    beside(slots = 1, trained = 32) { on =>
      on.session { session =>
        on.prompt(session, tokens(28, seed = 1))
        on.check(session -> 1)
        for position <- 29 to 40 do
          on.read(session, Array(position % vocab), kept = 1)
          assert(!on.drafter.follows(session), s"position $position")
      }
    }
  }

  test("a rehearsal in a context of a few positions leaves the draft model ready") {
    beside(slots = 1) { on =>
      on.drafter.rehearse(8)
      assertEquals(on.drafter.most, Longest)
    }
  }

  test("without memory the drafts end and the sequences go on") {
    for how <- Seq("asked", "lost cache") do beside(slots = 1) { on =>
      on.session { session =>
        on.prompt(session, tokens(12, seed = 1))
        assertEquals(on.drafter.most, Longest)
        assert(on.drafter.cacheBytes(64) > 0)
        if how == "asked" then assert(on.drafter.giveBack())
        else
          on.reading.loses = true
          on.prompt(session, tokens(Batch, seed = 2))
        assertEquals((on.drafter.most, on.drafter.cacheBytes(64)), (0, 0L))
        assert(!on.drafter.follows(session) && !on.drafter.giveBack())
        on.read(session, Array(3), kept = 1)
        on.drafter.draftBatch(Seq(on.drafter.Start(session, 0, 1)), Longest, None)((_, _) => fail("nothing is there to draft"))
      }
    }
  }

  test("one draft session is used again for two live sequences that draft in turn") {
    beside(slots = 1) { on =>
      on.session { a => on.session { b =>
        on.prompt(a, tokens(12, seed = 1))
        on.check(a -> 2)
        on.prompt(b, tokens(15, seed = 2))
        on.check(b -> 3)
        on.read(a, tokens(1, seed = 4), kept = 1)
        on.check(a -> 5)
        assertEquals(on.reading.sessions, 1)
      } }
    }
  }

  test("a draft model keeps the confidence it was made with") {
    beside(slots = 1, sure = 0.9) { on =>
      assertEquals(on.drafter.minConfidence, Some(0.9))
    }
  }

  test("a given-up sequence releases its draft session at the next follow, and giveBack releases all") {
    beside(slots = 2) { on =>
      on.session { a => on.session { b =>
        on.prompt(a, tokens(12, seed = 1))
        on.prompt(b, tokens(12, seed = 2))
        on.check(a -> 1)
        on.check(b -> 2)
        a.release()
        on.read(b, Array(3), kept = 1)
        assertEquals(on.reading.released, 1)
        on.check(b -> 4)
        assert(on.drafter.giveBack())
        assertEquals(on.reading.released, 2)
      } }
    }
  }
