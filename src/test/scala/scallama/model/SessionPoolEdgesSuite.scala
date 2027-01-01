package scallama.model

import scallama.{CardSuite, Fixtures}
import scallama.backend.{CpuBackend, KvCacheType, KvLayout, KvPool, Span}
import scallama.cuda.CudaBackend
import scala.util.Using

/** Edge cases for SessionCache KV pooling: pinned host budgets and attach/detach failures. */
class SessionPoolEdgesSuite extends CardSuite:
  private val context = 320
  private val width = 16
  private def layout(n: Int): KvLayout = KvLayout.dense(n, Seq(width))

  test("a detach that fails before removing the pool leaves the slot unusable after reset") {
    val attach = IllegalStateException("failed after attaching the pool")
    val detach = IllegalStateException("failed before detaching the pool")
    val backend = new CpuBackend():
      override def poolKv(cache: KvCache, pool: Option[KvPool]): Unit =
        if pool.isEmpty then throw detach
        super.poolKv(cache, pool)
        throw attach

    Using.resource(backend) { cpu =>
      val cache = new SessionCache[cpu.type](cpu, layout, context, paged = false, first = context)(Some((_, _, _, _, _) => ()))
      try
        val failure = intercept[IllegalStateException](cache.makePool(1, context))
        assert((failure eq attach) && failure.getSuppressed.contains(detach))
        cache.windBack(0)
        assert(!cache.usable)
      finally cache.release()
    }
  }

  test("two CUDA lanes sharing one MiB continue without reserving a pinned block") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Native)) { backend =>
      val lanes = Seq.fill(2)(new SessionCache[backend.type](backend, layout, context, paged = false, first = context,
        pooling = true, host = (1L << 20) / 2)(Some((_, _, _, _, _) => ())))
      try
        val data = backend.alloc(context * width)
        backend.write(data, Array.fill(context * width)(1f), context * width)
        for lane <- lanes do
          backend.kvStore(lane.cache, 0, Span(0, context, 0), data, data)
          assert(lane.room(context + 1, context))
        assert(lanes.forall(_.out.isEmpty))
      finally lanes.foreach(_.release())
    }
  }

  test("a CUDA lane forgets its oldest pages and keeps paging within one pinned block") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Native)) { backend =>
      val rows = KvPool.Rows
      val wide = 8192 // a page of FP16 keys and values is 2 MiB
      val ctx = 2 * rows
      val denseLayout = (n: Int) => KvLayout.dense(n, Seq(wide))
      val cache = new SessionCache[backend.type](backend, denseLayout, ctx, paged = false, first = ctx,
        host = 33L << 20)(Some((_, _, _, _, _) => ()))
      try
        val data = backend.alloc(rows * wide)
        backend.write(data, Array.fill(rows * wide)(1f), rows * wide)
        def write(at: Int): Unit = backend.kvStore(cache.cache, 0, Span(0, rows, cache.row(at)), data, data)
        write(0)
        write(rows)
        cache.makePool(1, ctx)
        val out = cache.out.get
        // Sixteen evictions fill the block. Walk past its end twice.
        for cut <- 0 until 35 do
          val at = ctx + cut * rows
          assert(cache.room(at + rows, at), s"cut ${cut + 1}")
          write(at)
          assertEquals(cache.pool.get.page(0, 0), cut + 1)
          if cut == 16 then assert(!out.out(0, 0) && out.out(0, 15), "the oldest copy was forgotten and the recent copy survived")
        assert(out.kept > 0 && !out.out(0, 0))
        assert(out.out(0, 34), "the most recent eviction is still available")
      finally cache.release()
    }
  }
