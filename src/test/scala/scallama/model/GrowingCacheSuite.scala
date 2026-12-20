package scallama.model

import scallama.{Engine, EngineOptions, Fixtures}
import scallama.backend.{Backend, CpuBackend, KvLayer, KvLayout, KvPages, PageAllocation}
import scallama.cuda.CudaBackend
import scala.util.Using

/** A session's cache begins small and is enlarged as the sequence grows. What the model
  * computes must not depend on that: the same logits whether the cache was enlarged five
  * times on the way or had all its positions from the first.
  */
class GrowingCacheSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  test("a fresh prompt that fits the reservation can be batched despite the full context's ring lookback") {
    Using.resource(CpuBackend()) { backend =>
      val layout = (n: Int) => KvLayout.windowed(n, Vector(1, 1), Vector(4096, Int.MaxValue))(_ => 256)
      val cache = new SessionCache[backend.type](backend, layout, 5120, paged = false, first = 4096)(Some((_, _, _, _, _) => ()))
      try
        cache.keep(1500)
        assert(cache.passRoom(0, 1500) >= 1500)
        assertEquals(cache.passRoom(4095, 2), 1, "a pass beyond the reservation still observes the lookback")
      finally cache.release()
    }
  }

  /** The logits of every pass of a sequence that fills the context in passes of mixed sizes,
    * goes back to the middle and goes on from there, with a cache that begins at `first`.
    */
  private def walked(backend: Backend, first: Int): Seq[List[Float]] =
    modelFile(23) { file =>
      val model   = Transformer(backend, file, maxBatch = batch)
      val session = model.newSession(context, paged = false, first = first, cuts = false, pages = false)
      def passes(sizes: Seq[Int]) = sizes.map(n => session.eval(Input.tokens(tokens(n, session.position))).toList)
      val there = passes(Seq(1, 1, 3, 1, 4, 1, 1, 9, 1, 2, 1, 16, 1, 1))
      assert(session.reservedPositions >= session.position)
      val back  = session.truncate(session.position / 2)
      there ++ passes(Seq(1, 2, 1, 5, 1)) ++ passes(Seq.fill(context - session.position)(1)) :+ List(back.toFloat)
    }

  test("the processor's backend computes the same with a cache that grew as with a whole one") {
    for first <- Seq(1, 2, 5, 8, 33) do assertEquals(walked(CpuBackend(), first), walked(CpuBackend(), context), s"first $first")
  }

  test("the device computes the same with a cache that grew as with a whole one") {
    assume(Fixtures.hasCuda, "no CUDA device")
    def on(first: Int) = Using.resource(CudaBackend())(walked(_, first))
    val whole = on(context)
    for first <- Seq(1, 5, 33) do assertEquals(on(first), whole, s"first $first")
  }

  test("a cache has memory for what was written and no more than twice that, and none beyond the context") {
    modelFile(5) { file =>
      val model   = Transformer(CpuBackend(), file, maxBatch = batch)
      val session = model.newSession(context, paged = false, first = 2, cuts = false, pages = false)
      assertEquals(session.reservedPositions, 2)
      for _ <- 0 until context do
        assert(session.room(1))
        session.eval(Input.tokens(tokens(1, session.position)))
        assert(session.reservedPositions >= session.position && session.reservedPositions <= Math.max(2, 2 * session.position), session.reservedPositions)
      assertEquals(session.reservedPositions, context)
      assert(!session.room(1))
      intercept[ContextOverflow](session.eval(Input.tokens(tokens(1, 0))))
    }
  }

  test("a layer that is a ring is taken over whole, one that is not by the rows written") {
    val ring = KvLayer(4, 10, 3)
    assertEquals(KvLayout.kept(ring, ring, 500), 10)
    assertEquals(KvLayout.kept(KvLayer(4, 8, Int.MaxValue), KvLayer(4, 16, Int.MaxValue), 6), 6)
    assertEquals(KvLayout.kept(KvLayer(4, 8, 12), KvLayer(4, 11, 12), 8), 8)
    intercept[IllegalArgumentException](KvLayout.kept(KvLayer(4, 16, 3), KvLayer(4, 8, 3), 1))
  }

  test("the engine chooses a context: all of it for one request, a share of half the free memory for several") {
    val bytes   = (positions: Int) => positions * 1000L
    val chosen  = EngineOptions(contextAsFits = true)
    assertEquals(Engine.slotContext(131072, EngineOptions(contextSize = 131072), Some(1L), bytes), 131072) // asked for: as asked
    assertEquals(Engine.slotContext(131072, chosen, Some(1L << 40), bytes), 131072)
    assertEquals(Engine.slotContext(131072, chosen, Some(1L), bytes), 131072) // one request: as far as memory takes it
    assertEquals(Engine.slotContext(131072, chosen.copy(parallel = 4), Some(8L * 20000 * 1000), bytes), 19968)
    assertEquals(Engine.slotContext(131072, chosen.copy(parallel = 4), Some(1000L), bytes), 4096) // never less than before
    assertEquals(Engine.slotContext(2048, chosen.copy(parallel = 4), Some(1000L), bytes), 2048)
    assertEquals(Engine.slotContext(131072, chosen, None, bytes), 4096) // a device that does not say what is free
    assertEquals(Engine.cacheBudget(8192, 4, Some(1L << 40), bytes), Engine.CacheBudget((4 * 8192 - 4096) * 1000L, bytes(4096), (4 * 8192 - 4096) * 1000L))
    // Shared pages: each slot may need its own whole final page.
    val pageBytes = Some(PageAllocation.single(bytes(KvPages.BlockSize)))
    // Decoded weights, which give their memory back, leave free only growth beyond the first slot's beginning.
    assertEquals(Engine.cacheBudget(8191, 4, Some(1L << 40), bytes, pageBytes), Engine.CacheBudget(4 * bytes(8192), 0L, 4 * bytes(8192) - bytes(4096)))
    assertEquals(Engine.cacheBudget(8191, 4, Some(10_000_000L), bytes, pageBytes), Engine.CacheBudget(5_000_000L, 4 * bytes(8192) - 5_000_000L, 5_000_000L))
    assertEquals(Engine.cacheBudget(131072, 1, Some(10_000_000L), bytes).reserved, 5_000_000L)
    assertEquals(Engine.cacheBudget(2048, 1, None, bytes), Engine.CacheBudget(0L, bytes(2048), 0L))
    assertEquals(Engine.cacheBudget(8192, 1, None, bytes, allocated = bytes(4096)), Engine.CacheBudget(bytes(4096), 0L, bytes(4096)))
    // A backend without growth owns the whole first slot when prefetch is called.
    assertEquals(Engine.cacheBudget(8192, 2, None, bytes, grows = false), Engine.CacheBudget(bytes(8192), bytes(8192), bytes(8192)))
    assertEquals(Engine.cacheBudget(8192, 1, None, bytes, allocated = bytes(8192), grows = false), Engine.CacheBudget(0L, 0L, 0L))
  }

  test("a context that is asked for holds a position at least") {
    intercept[IllegalArgumentException](EngineOptions(contextSize = 0))
    intercept[IllegalArgumentException](EngineOptions(contextSize = -1))
    assertEquals(EngineOptions(contextSize = 0, contextAsFits = true).contextAsFits, true) // the engine chooses: the number is not read
  }
