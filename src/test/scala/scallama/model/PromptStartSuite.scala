package scallama.model

import scallama.{CardSuite, Fixtures}
import scallama.backend.{Backend, CpuBackend, CpuQ8Kv, KvCacheType}
import scallama.cuda.CudaBackend
import scala.util.Using

/** A sequence that outgrows its cache goes on: the oldest rows behind its first ones are
  * taken out, and the first ones turned on to stand before what is left.
  */
abstract class GoingOnTests(format: KvCacheType) extends CardSuite:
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
      assert(!session(Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch), cuts = true).slides) // a decision head reads it all
    }
    modelFile(33, everywhere = true) { file =>
      val model = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      assert(session(model, cuts = true).slides)
      val ends = session(model, cuts = false)
      for at <- 0 until room do ends.eval(Input.tokens(tokens(1, at)))
      assert(!ends.slides && !ends.room(1))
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

  test("skipping the middle turns every retained key to stand just before the tail") {
    modelFile(35, everywhere = true) { file =>
      Using.resource(CpuBackend(kvCacheType = format)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = batch)
        val going = session(model, cuts = true)
        val prompt = Input.tokens(tokens(120, 0))
        going.keep(prompt.length)
        val ends = going.plan(prompt.length).getOrElse(fail("expected to skip the middle"))
        assertEquals((ends.lead, ends.resume), (6, 108))
        val first = prompt.take(6)
        val tail = prompt.drop(108) :+ Input.token(1)
        going.eval(first): Unit
        def keys = going.cache match
          case cache: CpuBackend.Kv => Vector.tabulate(model.config.layers) { l =>
            cache.packed.fold(cache.k(l).take(6 * headDim))(p => CpuQ8Kv.floats(p.k(l), 0, 6, headDim))
          }
          case _ => fail("expected a CPU cache")
        val before = keys
        going.skip(prompt.slice(6, 108))
        val after = keys
        // This model has one eight-wide key per row. Its two halves pair at frequencies 1, .1, .01 and .001.
        for l <- before.indices do
          val turned = before(l).clone()
          for row <- 0 until 6; pair <- 0 until 4 do
            val angle = 102.0 / Math.pow(10.0, pair)
            val (c, s) = (Math.cos(angle).toFloat, Math.sin(angle).toFloat)
            val i = row * headDim + pair
            val (x, y) = (before(l)(i), before(l)(i + 4))
            turned(i) = c * x - s * y
            turned(i + 4) = s * x + c * y
          // Each row fits in one Q8 block with its own half-precision scale.
          if format == KvCacheType.Q8 then
            for row <- 0 until 6 do
              val indices = row * headDim until (row + 1) * headDim
              val peak = indices.map(i => Math.abs(turned(i))).max
              val scale = java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(peak / 127f))
              assert(scale > 0f)
              for i <- indices do turned(i) = scale * Math.rint(turned(i) / scale).toFloat
          assertEquals(after(l).toList, turned.toList, s"layer $l")

        val actual = going.eval(tail).clone()
        val compact = Using.resource(session(model, cuts = false))(_.eval(first ++ tail).clone())
        going.close()
        // Q8 rounds the first six keys a second time when they turn.
        val error = Fixtures.relativeError(actual, compact)
        assert(error < (if format == KvCacheType.Q8 then 2e-2 else 2e-5), error)
      }
    }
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
  private def windowed(backend: Backend, maxBatch: Int, steps: Seq[Int], seen: Int = window): (Seq[Array[Float]], Int) =
    modelFile(36, seen = seen) { file =>
      val model = Transformer(backend, file, maxBatch = maxBatch)
      val going = session(model, cuts = true)
      assert(going.slides)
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

  test("a window over nearly all that is held leaves few rows to take out, and the sequence still goes on") {
    // Whole layers would lose more rows at a time, so their logits say nothing here.
    val (_, away) = windowed(CpuBackend(kvCacheType = format), batch, Seq.fill(2 * room)(1), seen = room - batch - 1)
    assert(away >= room, away)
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

class PromptStartSuite extends GoingOnTests(KvCacheType.Native)

/** The same with the 8-bit cache. */
class GoingOnQ8Suite extends GoingOnTests(KvCacheType.Q8)
