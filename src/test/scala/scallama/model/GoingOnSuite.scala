package scallama.model

import scallama.Fixtures
import scallama.backend.{Backend, CpuBackend, KvCacheType}
import scallama.cuda.CudaBackend
import scala.util.Using

/** A sequence that outgrows its cache goes on: the oldest rows behind its first ones are
  * taken out, and the first ones turned on to stand before what is left.
  */
abstract class GoingOnTests(format: KvCacheType) extends munit.FunSuite:
  import SlidingWindowFixture.*
  private val room = 24 // positions held at once, of which the first four are what stays
  private val steps = Seq(1, 3, 1, 1, 4, 2, 1, 1, 1, 4, 1, 3, 1, 1, 2, 1, 4, 1, 1, 1, 3, 1, 1, 4, 1, 2, 1, 1, 4, 1, 1, 3, 1, 2, 4, 1, 1, 1, 2, 1)

  private def session(model: Transformer, cuts: Boolean, context: Int = room) =
    val made = model.newSession(context, paged = false, first = 8, cuts = cuts, pages = false)
    made.keep(4)
    made

  /** The logits of every pass of a sequence nearly three times as long as what is held of it. */
  private def walked(backend: Backend): (Seq[Array[Float]], Int) =
    modelFile(31, everywhere = true) { file =>
      val model = Transformer(backend, file, maxBatch = batch)
      val going = session(model, cuts = true)
      val out = steps.map { n =>
        assert(going.room(n))
        going.eval(Input.tokens(tokens(n, going.position))).clone()
      }
      assert(going.position > 2 * room && going.reservedPositions == room)
      (out, going.cutAway)
    }

  test("a sequence goes on beyond what is held of it, and the device computes it as the processor does") {
    val (cpu, away) = walked(CpuBackend(kvCacheType = format))
    assert(away > room, away)
    assert(cpu.forall(_.forall(_.isFinite)))
    assume(Fixtures.hasCuda, "no CUDA device")
    val (device, same) = Using.resource(CudaBackend(kvCacheType = format))(walked(_))
    assertEquals(same, away)
    for (a, b) <- cpu.zip(device) do assert(Fixtures.relativeError(b, a) < 2e-2, Fixtures.relativeError(b, a))
  }

  test("until rows are taken out it is the sequence it would be without, and after that another") {
    modelFile(32, everywhere = true) { file =>
      val model = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      val (going, whole) = (session(model, cuts = true), session(model, cuts = false, context = context))
      for at <- 0 until room do
        assertEquals(going.eval(Input.tokens(tokens(1, at))).toList, whole.eval(Input.tokens(tokens(1, at))).toList, s"at $at")
      assertEquals(going.cutAway, 0)
      val (cut, uncut) = (going.eval(Input.tokens(tokens(1, room))).toList, whole.eval(Input.tokens(tokens(1, room))).toList)
      assertEquals(going.cutAway, (room - 4) / 4)
      assertNotEquals(cut, uncut)
    }
  }

  test("a model that cannot have rows taken out, and a sequence that was not asked to go on, end where the cache does") {
    modelFile(33, decision = true) { file =>
      assert(!session(Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch), cuts = true).goesOn) // a decision head reads it all
    }
    modelFile(33, everywhere = true) { file =>
      val model = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      assert(session(model, cuts = true).goesOn)
      val ends = session(model, cuts = false)
      for at <- 0 until room do ends.eval(Input.tokens(tokens(1, at)))
      assert(!ends.goesOn && !ends.room(1))
      intercept[ContextOverflow](ends.eval(Input.tokens(tokens(1, 0))))
    }
  }

  /** A prompt of `length` tokens on a new sequence, read as planned, and a token behind it. */
  private def prompted(backend: Backend, length: Int): (List[Float], Int, Int) =
    modelFile(35, everywhere = true) { file =>
      val model = Transformer(backend, file, maxBatch = batch)
      val going = session(model, cuts = true)
      val prompt = Input.tokens(tokens(length, 0))
      going.keep(length)
      val from = going.plan(length).fold(0) { ends =>
        going.eval(prompt.take(ends.lead)): Unit
        going.skip(prompt.slice(ends.lead, ends.resume))
        ends.resume
      }
      prompt.drop(from).grouped(batch).foreach(going.eval(_))
      (going.eval(Input.tokens(tokens(1, length))).toList, going.position, going.cutAway)
    }

  test("a prompt longer than what is held is read at its beginning and its end, and not at all in between") {
    val (short, _, none) = prompted(CpuBackend(kvCacheType = format), room - 2)
    assertEquals(none, 0) // one that fits is read whole
    val (logits, position, away) = prompted(CpuBackend(kvCacheType = format), 5 * room)
    // A quarter of the room for its first positions, three quarters of the rest for its last.
    assertEquals((position, away), (5 * room + 1, 5 * room - room / 4 - (room - room / 4) / 4 * 3))
    assert(logits.forall(_.isFinite) && logits != short)
    assume(Fixtures.hasCuda, "no CUDA device")
    val (device, _, same) = Using.resource(CudaBackend(kvCacheType = format))(prompted(_, 5 * room))
    assertEquals(same, away)
    assert(Fixtures.relativeError(device.toArray, logits.toArray) < 2e-2)
  }

  test("it is wound back into what is held, and begins anew from where rows were taken out") {
    modelFile(34, everywhere = true) { file =>
      val model = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      val going = session(model, cuts = true)
      for at <- 0 until 2 * room do going.eval(Input.tokens(tokens(1, at)))
      val (away, end) = (going.cutAway, going.position)
      assert(away > 0)
      // The newest positions are there to go back to, and what is computed from there is what it was.
      val again = going.eval(Input.tokens(tokens(1, end))).toList
      assertEquals(going.truncate(end), end)
      assertEquals(going.eval(Input.tokens(tokens(1, end))).toList, again)
      // What was taken out is not, and neither is what stood before it: the sequence begins anew.
      assertEquals(going.truncate(4 + away - 1), 0)
      assertEquals(going.cutAway, 0)
      val fresh = session(model, cuts = true)
      assertEquals(going.eval(Input.tokens(tokens(3, 0))).toList, fresh.eval(Input.tokens(tokens(3, 0))).toList)
    }
  }

/** The logits of every pass of a model with windows and borrowed keys, nearly three times
    * as long as what is held of it, its rings as large as a pass needs (`maxBatch` 4) or every
    * layer whole (`maxBatch` the context): the two are the same model.
    */
  private def windowed(backend: Backend, maxBatch: Int, steps: Seq[Int]): (Seq[Array[Float]], Int) =
    modelFile(36) { file =>
      val model = Transformer(backend, file, maxBatch = maxBatch)
      val going = session(model, cuts = true)
      assert(going.goesOn)
      val out = steps.map { n =>
        assert(going.room(n), s"at ${going.position}")
        going.eval(Input.tokens(tokens(n, going.position))).clone()
      }
      (out, going.cutAway)
    }

  test("a model with windows and borrowed keys goes on: its rings move on with what is taken out, as whole layers would") {
    val (rings, away) = windowed(CpuBackend(kvCacheType = format), batch, steps)
    val (whole, same) = windowed(CpuBackend(kvCacheType = format), context, steps)
    assert(away > room, away)
    assertEquals(same, away)
    for (a, b) <- rings.zip(whole) do assertEquals(a.toList, b.toList)
    assume(Fixtures.hasCuda, "no CUDA device")
    val (device, also) = Using.resource(CudaBackend(kvCacheType = format))(windowed(_, batch, steps))
    assertEquals(also, away)
    for (a, b) <- rings.zip(device) do assert(Fixtures.relativeError(b, a) < 2e-2, Fixtures.relativeError(b, a))
  }

  test("a prompt longer than what is held, to a model with windows, is read at both ends as whole layers read it") {
    def read(backend: Backend, maxBatch: Int): (List[Float], Int) =
      modelFile(37) { file =>
        val model = Transformer(backend, file, maxBatch = maxBatch)
        val going = session(model, cuts = true)
        val prompt = Input.tokens(tokens(5 * room, 0))
        going.keep(prompt.length)
        val from = going.plan(prompt.length).fold(0) { ends =>
          prompt.take(ends.lead).grouped(batch).foreach(going.eval(_))
          going.skip(prompt.slice(ends.lead, ends.resume))
          ends.resume
        }
        prompt.drop(from).grouped(batch).foreach { part =>
          assert(going.room(part.length))
          going.eval(part)
        }
        // And an answer behind it that is cut as it goes.
        for _ <- 0 until 2 * room do
          assert(going.room(1))
          going.eval(Input.tokens(tokens(1, going.position)))
        (going.eval(Input.tokens(tokens(1, going.position))).toList, going.cutAway)
      }
    val (rings, away) = read(CpuBackend(kvCacheType = format), batch)
    val (whole, same) = read(CpuBackend(kvCacheType = format), context)
    assert(away > 0)
    assertEquals((rings, away), (whole, same))
    assume(Fixtures.hasCuda, "no CUDA device")
    val (device, _) = Using.resource(CudaBackend(kvCacheType = format))(read(_, batch))
    assert(Fixtures.relativeError(device.toArray, rings.toArray) < 2e-2)
  }

  test("a failed pass of a model with windows leaves no rows counted as taken out") {
    modelFile(37) { file =>
      val model = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      val going = session(model, cuts = true)
      for _ <- 0 until 2 * room do
        assert(going.room(1))
        going.eval(Input.tokens(tokens(1, going.position))): Unit
      assert(going.cutAway > 0)
      intercept[Exception](going.eval(Input.tokens(Array(vocab + 5))))
      assertEquals(going.position, 0)
      assertEquals(going.cutAway, 0)
      assert(going.room(room)) // a sequence that begins anew has all the room there is
    }
  }

class GoingOnSuite extends GoingOnTests(KvCacheType.Native)

/** The same with the 8-bit cache. */
class GoingOnQ8Suite extends GoingOnTests(KvCacheType.Q8)
