package scallama.model

import scallama.CardSuite
import scallama.backend.{Backend, CpuBackend, KvCacheType}
import scallama.cuda.CudaBackend
import scala.util.Using

/** A sequence that keeps a pool of the pages of its cache between its first rows and the
  * newest: the pool is made in place, given up only where that loses nothing, and the
  * sequence computes what it computes without one.
  */
abstract class PoolTests(format: KvCacheType) extends CardSuite:
  import SlidingWindowFixture.*

  /** A session of `context` positions that goes on, its first four rows what stays. */
  private def session(model: Transformer, context: Int) =
    val made = model.newSession(context, paged = false, first = 8, cuts = true, pages = false)
    made.keep(4)
    made

  /** One pass of `n` tokens on both sessions, its logits compared. */
  private def pass(a: Transformer#Session, b: Transformer#Session, n: Int): Unit =
    assert(a.room(n) && b.room(n), s"at ${a.position}")
    assertEquals(a.eval(Input.tokens(tokens(n, a.position))).toList, b.eval(Input.tokens(tokens(n, b.position))).toList)

  /** `passes` compared passes of varied length, of 1 to 4 tokens. */
  private def walked(a: Transformer#Session, b: Transformer#Session, passes: Int): Unit =
    for at <- 0 until passes do pass(a, b, 1 + at % 4)

  /** `passes` passes of varied length, of 1 to 4 tokens, on one session alone. */
  private def walked(a: Transformer#Session, passes: Int): Unit =
    for at <- 0 until passes do
      assert(a.room(1 + at % 4))
      a.eval(Input.tokens(tokens(1 + at % 4, a.position))): Unit

  /** The logits of every pass of both sessions, collected: the first made a pool of two
    * pages once 150 positions are written, as the first test walks them.
    */
  private def collected(backend: Backend): (Seq[Array[Float]], Seq[Array[Float]]) =
    modelFile(38, everywhere = true, trained = 256) { file =>
      val model  = Transformer(backend, file, maxBatch = batch)
      val (a, b) = (session(model, 256), session(model, 256))
      val logits = for at <- 0 until 92 yield
        if at == 60 then a.makePool(2, a.position) // 150 positions written
        val n = 1 + at % 4
        assert(a.room(n) && b.room(n), s"at ${a.position}")
        (a.eval(Input.tokens(tokens(n, a.position))).clone(), b.eval(Input.tokens(tokens(n, b.position))).clone())
      (logits.map(_._1), logits.map(_._2))
    }

  /** The logits of every pass of one session that makes a pool of `pages` pages and walks
    * beyond its cache — pages out, the pool kept, rows taken out in whole pages, every pass
    * finite — and the pages its pool holds after each pass, by layer and slot.
    */
  private def paged(backend: Backend, pages: Int = 1): (Seq[Array[Float]], Seq[Seq[Seq[Int]]]) =
    modelFile(40, everywhere = true, trained = 256) { file =>
      val model  = Transformer(backend, file, maxBatch = batch)
      val pooled = session(model, 96 + 64 * pages)
      walked(pooled, 28 + 26 * (pages - 1)) // 70 positions a page and more: the rows of the pool and a few behind
      pooled.makePool(pages, pooled.position)
      assert(pooled.pool.isDefined)
      val passes = for at <- 0 until 104 yield
        val n = 1 + at % 4
        assert(pooled.room(n), s"at ${pooled.position}")
        val pass = pooled.eval(Input.tokens(tokens(n, pooled.position))).clone()
        assert(pass.forall(_.isFinite), s"at ${pooled.position}")
        val pool = pooled.pool.get
        (pass, (0 until pool.layers).filter(pool.pooled).map(l => (0 until pool.pages).map(pool.page(l, _))))
      assert(pooled.cutAway > 0 && pooled.cutAway % 64 == 0 && pooled.pool.isDefined, s"${pooled.cutAway} rows out")
      (passes.map(_(0)), passes.map(_(1)))
    }

  test("a pool in place computes what the sequence computes without one") {
    for everywhere <- Seq(true, false) do
      modelFile(38, everywhere = everywhere, trained = 256) { file =>
        val model           = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
        val (pooled, whole) = (session(model, 256), session(model, 256))
        walked(pooled, whole, 60) // 150 positions written
        assert(pooled.position >= 4 + 2 * 64)
        pooled.makePool(2, pooled.position)
        walked(pooled, whole, 32) // to 230 positions
        assert(pooled.reservedPositions > 8 && pooled.pool.isDefined)
        assert(pooled.pool.get.from == 4 && pooled.pool.get.until == 132)
      }
  }

  test("the device computes with a pool in place what it computes without, and what the processor does") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    val (pooled, whole) = Using.resource(CudaBackend(kvCacheType = format))(collected(_))
    val (processor, _)  = collected(CpuBackend(kvCacheType = format))
    for (a, b) <- pooled.zip(whole) do assert(scallama.Fixtures.relativeError(a, b) < 1e-6, scallama.Fixtures.relativeError(a, b))
    for (a, b) <- processor.zip(pooled) do assert(scallama.Fixtures.relativeError(b, a) < 2e-2, scallama.Fixtures.relativeError(b, a))
  }

  test("winding back behind the pool keeps it, into it gives it up") {
    modelFile(39, everywhere = true, trained = 256) { file =>
      val model           = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      val (pooled, whole) = (session(model, 256), session(model, 256))
      walked(pooled, whole, 60)
      pooled.makePool(2, pooled.position)
      walked(pooled, whole, 32)
      val end = pooled.position
      // Behind the pool it is kept, and the sequence is wound back to where it was asked.
      assertEquals(pooled.truncate(end - 3), end - 3)
      assertEquals(whole.truncate(end - 3), end - 3)
      assert(pooled.pool.isDefined)
      // Into the pool it is given up, and what is left computes what the other does.
      assertEquals(pooled.truncate(100), 100)
      assertEquals(whole.truncate(100), 100)
      assert(pooled.pool.isEmpty)
      walked(pooled, whole, 8)
    }
  }

  test("a sequence that goes on beyond its cache pages out, its pool kept") {
    val (processor, _) = paged(CpuBackend(kvCacheType = format))
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    val (device, _) = Using.resource(CudaBackend(kvCacheType = format))(paged(_))
    for (a, b) <- processor.zip(device) do
      assert(scallama.Fixtures.relativeError(b, a) < 2e-2, s"${scallama.Fixtures.relativeError(b, a)}")
  }

  test("pages that left come back by the scores of the passes, the device choosing what the processor does") {
    val (_, tables) = paged(CpuBackend(kvCacheType = format), pages = 2)
    // A page that was in the pool, left it and is in it again: in, out, in, in that order.
    def back(tables: Seq[Seq[Seq[Int]]]): Boolean = tables.head.indices.exists { l =>
      val held = tables.map(_(l).toSet)
      held.flatten.distinct.exists { page =>
        val runs = held.map(_(page)).foldLeft(List.empty[Boolean])((seen, in) => if seen.headOption.contains(in) then seen else in :: seen)
        runs.reverse.dropWhile(!_).containsSlice(Seq(true, false, true))
      }
    }
    assert(back(tables), s"no page came back: ${tables.map(_.head).distinct}")
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    val (_, device) = Using.resource(CudaBackend(kvCacheType = format))(paged(_, pages = 2))
    if format == KvCacheType.Q8 then
      // Keys in 8 bits are rounded to a step of their block, the processor's from its floats and
      // the device's from its own, so near ties among the pages fall either way now and then.
      // Where they part, the two go on from different pages: the first half is held alike.
      assert(back(device), s"no page came back on the device: ${device.map(_.head).distinct}")
      assertEquals(device.take(device.length / 2), tables.take(tables.length / 2))
    else assertEquals(device, tables)
  }

  test("a pass of several rows chooses its pages inside, and each layer attends over what it chose") {
    modelFile(40, everywhere = true, trained = 256) { file =>
      val model  = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      val (a, b) = (session(model, 224), session(model, 224))
      for s <- Seq(a, b) do
        walked(s, 54)
        s.makePool(2, s.position)
      // Both walk alike until a pass of several rows changes the pages of `a` inside it.
      val found = (0 until 104).iterator.map { at =>
        val n = 1 + at % 4
        assert(a.room(n) && b.room(n), s"at ${a.position}")
        val before = tables(a)
        val pass   = a.eval(Input.tokens(tokens(n, a.position))).clone()
        val chosen = tables(a)
        if n > 1 && chosen != before then
          // `b` is given before the pass the pages `a` chose inside it: had `a` attended over
          // its pages as they were before, the two would differ.
          b.keys.place(chosen)
          assertEquals(b.eval(Input.tokens(tokens(n, b.position))).toList, pass.toList)
          assertEquals(tables(b), chosen)
          true
        else
          assertEquals(b.eval(Input.tokens(tokens(n, b.position))).toList, pass.toList)
          assertEquals(tables(b), chosen)
          false
      }.exists(identity)
      assert(found, "no pass of several rows brought a page back")
    }
  }

  test("a pool is made only where the sequence goes on, over rows that are there") {
    modelFile(41, everywhere = true, trained = 256) { file =>
      val model = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      val plain = model.newSession(256, paged = false, first = 8, cuts = false, pages = false)
      intercept[IllegalArgumentException](plain.makePool(2, plain.position))
      val made = session(model, 256)
      intercept[IllegalArgumentException](made.makePool(2, made.position))
      walked(made, 60)
      made.makePool(2, made.position)
      assert(made.pool.isDefined)
      intercept[IllegalArgumentException](made.makePool(2, made.position))
    }
  }

  /** The pages the pool of `s` holds, by pooled layer and slot; none where it has no pool. */
  private def tables(s: Transformer#Session): Seq[Seq[Int]] =
    s.pool.fold(Seq.empty[Seq[Int]])(pool => (0 until pool.layers).filter(pool.pooled).map(l => (0 until pool.pages).map(pool.page(l, _))))

  /** The logits of every pass of a session that keeps its pages, of a model trained for 256
    * positions with a context of as many, walked to four times that in passes of 1 to 4
    * tokens, every pass finite; and its pool's tables after each pass.
    */
  private def byItself(backend: Backend): (Seq[Array[Float]], Seq[Seq[Seq[Int]]]) =
    modelFile(42, everywhere = true, trained = 256) { file =>
      val model = Transformer(backend, file, maxBatch = batch)
      val s     = model.newSession(256, paged = false, first = 8, cuts = true, pages = true)
      s.keep(4)
      val passes = for at <- 0 until 410 yield
        val n = 1 + at % 4
        assert(s.room(n), s"at ${s.position}")
        val pass = s.eval(Input.tokens(tokens(n, s.position))).clone()
        assert(pass.forall(_.isFinite), s"at ${s.position}")
        (pass, tables(s))
      assert(s.pool.exists(_.from == 4) && s.cutAway > 2 * 256, s"${s.cutAway} rows out")
      (passes.map(_(0)), passes.map(_(1)))
    }

  test("a sequence that goes on makes its pool by itself, past what the model was trained for, the device as the processor") {
    val (processor, held) = byItself(CpuBackend(kvCacheType = format))
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    val (device, deviceHeld) = Using.resource(CudaBackend(kvCacheType = format))(byItself(_))
    for (a, b) <- processor.zip(device) do
      assert(scallama.Fixtures.relativeError(b, a) < 2e-2, s"${scallama.Fixtures.relativeError(b, a)}")
    assertEquals(deviceHeld, held)
  }

  test("a model whose layers borrow keys forgets where it would keep its pages") {
    modelFile(43, everywhere = false, trained = 256) { file =>
      val model = Transformer(CpuBackend(kvCacheType = format), file, maxBatch = batch)
      val s     = model.newSession(256, paged = false, first = 8, cuts = true, pages = true)
      s.keep(4)
      walked(s, 150)
      assert(s.pool.isEmpty && s.cutAway > 0, s"${s.cutAway} rows out")
    }
  }

class PoolSuite extends PoolTests(KvCacheType.Native)

/** The same with the 8-bit cache. */
class PoolQ8Suite extends PoolTests(KvCacheType.Q8)
