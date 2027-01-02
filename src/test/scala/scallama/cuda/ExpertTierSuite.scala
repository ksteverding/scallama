package scallama.cuda

import scallama.assertWaited
import scallama.backend.Footprint
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.util.Using
import scallama.ExpertFixture
import scallama.gguf.GgmlType

/** Processor only. Checks ranking, publication and the units of the promotion grant. */
class ExpertTierSuite extends munit.FunSuite:
  test("ties keep residents, ageing lets a new favourite replace a former favourite") {
    val heat = ExpertUses(4, Vector(0, 1), 2)
    assertEquals(heat.candidate, None)
    heat.observe(0, 10)
    heat.observe(1, 8)
    heat.observe(3, 7)
    assertEquals(heat.candidate, None)
    heat.age()
    heat.observe(3, 1)
    val move = heat.candidate.get
    assertEquals((move.old, move.fresh), (Some(1), 3))
    heat.withdraw(move)
    assertEquals(heat.slot(1), None)
    assertEquals(heat.slot(3), None)
    heat.observe(3, 100)
    heat.age()
    assertEquals(heat.candidate, None)
    heat.publish(move)
    assertEquals(heat.slot(3), Some(1))
    heat.observe(2, 10)
    assertEquals(heat.candidate.flatMap(_.old), Some(0))
  }

  test("a free place takes an expert that was never used, and none makes room for one") {
    val heat = ExpertUses(3, Vector(0, 1), 2)
    assertEquals(heat.candidate, None)
    heat.widen(2)
    val move = heat.candidate.get
    assertEquals((move.old, move.fresh, move.slot), (None, 2, 2))
    heat.withdraw(move)
    heat.publish(move)
    assert(heat.whole)
  }

  test("admission prices current uses and surplus heat over a pool turnover") {
    def admitted(slots: Int, cost: Double, misses: Double, victimHeat: Double = 0, uses: Int = 1): Boolean =
      val seed = 0 until slots
      val heat = ExpertUses(100, seed, 64)
      seed.foreach(heat.observe(_, victimHeat))
      heat.observe(99, 1)
      heat.missed(misses)
      heat.admit(99, uses, cost, 8 * (1 - slots / 100.0), true, _ => false)(_ => ())
      heat.residentAt(99)
    assert(admitted(65, 25.7 / 6.4, 5))
    assert(!admitted(10, 44.1 / 6.3, 5))
    assert(!admitted(65, 25.7 / 6.4, 65))
    assert(!admitted(65, 25.7 / 6.4, 5, victimHeat = 1))
    assert(!admitted(65, 16, 5))
    assert(admitted(10, 7, 65, uses = 8))
  }

  test("a transient stage can serve a batch without evicting a hotter resident") {
    val heat = ExpertUses(2, Vector(0), 4)
    heat.observe(0, 4)
    heat.observe(1, 3)
    heat.missed(2)
    heat.admit(1, 8, 3, 1, true, _ => false)(_ => fail("staging costs less"))
    heat.admit(1, 8, 3, 1, false, _ => false)(_ => ())
    assertEquals(heat.slot(1), Some(0))
  }

  test("a foreground upload protects the whole route and reserves no address twice") {
    val heat = ExpertUses(5, Vector(0, 1, 2), 4)
    heat.observe(3, 10)
    val move = heat.candidate.get
    heat.withdraw(move)
    heat.admit(3, 20, 1, 1, true, _ => false)(_ => fail("overwrote a background destination"))
    heat.observe(4, 4)
    heat.admit(4, 20, 1, 1, true, Set(0, 1))(_ => fail("evicted a selected resident"))
    heat.admit(4, 20, 1, 1, true, Set(1))(slot => assertEquals(slot, 0))
    heat.publish(move)
    assertEquals((heat.slot(4), heat.slot(1), heat.slot(3)), (Some(0), Some(1), Some(2)))
  }

  test("a claimed slot is nobody's until it is filled, and stays free when it is spoiled") {
    val heat = ExpertUses(6, IndexedSeq(0, 1), 64)
    heat.observe(0, 5)
    assertEquals(heat.claim(3, Set(1)), Some(0), "the only slot that is not held, however hot")
    assert(!heat.residentAt(0) && !heat.residentAt(3))
    assertEquals(heat.claim(3, _ => false), None, "it is on its way")
    assertEquals(heat.claim(4, Set(1)), None, "every slot is held or claimed")
    heat.spoiled(3, 0, there = true)
    assertEquals(heat.claim(4, Set(1)), Some(0), "the spoiled slot, without another victim")
    heat.filled(4, 0)
    heat.observe(4, 1)
    assert(heat.residentAt(1) && heat.slot(4).contains(0))
    assertEquals(heat.claim(3, _ => false), Some(1), "the coldest gives way")
  }

  test("a failed foreground write leaves a reusable vacancy and both experts unpublished") {
    val heat = ExpertUses(3, Vector(0), 4)
    heat.observe(1, 3)
    intercept[IllegalStateException] {
      heat.admit(1, 3, 2, 1, true, _ => false)(_ => throw IllegalStateException("copy failed"))
    }
    assertEquals(heat.slot(0), None)
    assertEquals(heat.slot(1), None)
    heat.observe(2, 2)
    heat.admit(2, 3, 2, 1, true, _ => false)(_ => ())
    assertEquals(heat.slot(2), Some(0))
    assertEquals(heat.candidate.map(_.fresh), Some(1))
  }

  test("one token can pay for a fraction of an expert and idle time buys no credit") {
    assertEquals(ExpertPromotions.budget(1_000_000L, 8.0), 1_600_000.0)
    assertEquals(ExpertPromotions.budget(0L, 8.0), 0.0)
    assertEquals(ExpertUses.period(128, 8), 16)
  }

  test("only spare bytes pay for residence, and streaming needs room for the whole stage") {
    val sizes = Seq(ExpertPools.Size(4, 20, 2), ExpertPools.Size(6, 20, 2))
    def plan(extra: Long, cap: Option[Long] = None) =
      ExpertPools.partial(sizes, 120, Footprint.ScratchReserve + 500 + extra, 500, cap)
    assertEquals(plan(220), ExpertPools.Partial(Seq(10, 10), 120))
    assertEquals(plan(220, Some(50)), ExpertPools.Partial(Seq(5, 5), 120))
    assertEquals(plan(100), ExpertPools.Partial(Seq(10, 10), 0))
    assertEquals(plan(0), ExpertPools.Partial(Seq(0, 0), 0))
  }

  test("the workspace holds the caches to come, the scratch and the stage of a pool filled by use, or all that is free") {
    val reserve = Footprint.ScratchReserve
    assertEquals(ExpertPools.work(free = 10 * reserve, outstanding = 500, stage = 120), reserve + 620)
    assertEquals(ExpertPools.work(free = 10 * reserve, outstanding = 500, stage = 0), reserve + 500)
    assertEquals(ExpertPools.work(free = reserve + 600, outstanding = 500, stage = 120), reserve + 600)
    // Gemma 4 26B on 16 GB: 3.41 GB of slots, and of what is left all but 128 MiB is lent, 5.33 GB, as far as a cap lets it.
    def onCard(cap: Option[Long]) = ExpertPools.onCard(3_410_000_000L, free = 5_600_000_000L, outstanding = 3_860_000_000L, cap)
    assertEquals(Seq(None, Some(9_000_000_000L), Some(7_000_000_000L)).map(onCard), {
      val all = 3_410_000_000L + 3_860_000_000L + reserve - (128L << 20)
      Seq(all, all, 7_000_000_000L)
    })
  }

  test("small transfer grants assemble exactly one expert across its three mapped matrices") {
    // Before each matrix of NVFP4 the card has the expert's factor of it, which a grant may cut through.
    for (tpe, grant) <- Seq(GgmlType.Q8_0 -> 113L, GgmlType.NVFP4 -> 113L, GgmlType.NVFP4 -> 3L) do Using.resource(Arena.ofShared()) { arena =>
      def tensor(seed: Int) = ExpertFixture.quantized("weights", IArray(3, 64, 64), tpe, seed, arena)
      val set = DevExperts(0, tensor(1), tensor(2), tensor(3), 1)
      val out = arena.allocate(set.slotBytes)
      for first <- 0L until set.slotBytes by grant do
        set.copyTo(2, first, out.asSlice(first, grant.min(set.slotBytes - first)))
      val expected = Seq(set.gate, set.up, set.down).flatMap { t =>
        val bytes = t.data.byteSize() / 3
        t.factors.toSeq.flatMap(f => MemorySegment.ofArray(Array(f(2))).toArray(ValueLayout.JAVA_BYTE)) ++
          t.data.asSlice(2 * bytes, bytes).toArray(ValueLayout.JAVA_BYTE)
      }
      // Behind them only what fills the last word that a product may read.
      assertEquals(out.toArray(ValueLayout.JAVA_BYTE).toSeq, expected.padTo(set.slotBytes.toInt, 0.toByte), clues(tpe, grant))
      assert(set.slotBytes - expected.length < DevExperts.LoadBoundary, clues(tpe))
    }
  }

  test("an expert in a codebook format begins and ends each matrix on a whole word, beyond which its kernels read nothing") {
    val books = Seq(GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S)
    val blocked = scallama.model.DeviceNeeds.nativeFormats.toSeq.filter(_.blockElems > 1)
    Using.resource(Arena.ofShared()) { arena =>
      for book <- books; other <- blocked; (inner, outer) <- Seq((book, other), (other, book)) do
        // The narrowest expert there can be: a row has whole blocks.
        val (dim, hidden) = (inner.blockElems, outer.blockElems)
        def tensor(rows: Int, cols: Int, tpe: GgmlType) = ExpertFixture.quantized("weights", IArray(2, rows, cols), tpe, 1, arena)
        val set = DevExperts(0, tensor(hidden, dim, inner), tensor(hidden, dim, inner), tensor(dim, hidden, outer), 1)
        assertEquals(Seq(set.upAt, set.downAt, set.slotBytes).map(_ % 4), Seq(0L, 0L, 0L), clues(inner, outer))
    }
  }

  test("a busy, partial or failed promotion never exposes its slot or waits on the token") {
    import java.util.concurrent.{CountDownLatch, TimeUnit}
    import java.util.concurrent.atomic.AtomicBoolean
    import scala.concurrent.duration.*
    Using.resource(Arena.ofShared()) { arena =>
      def tensor(seed: Int) = ExpertFixture.quantized("expert", IArray(2, 64, 64), GgmlType.Q8_0, seed, arena)
      val set = DevExperts(0, tensor(1), tensor(2), tensor(3), 1)
      val tier = ExpertTier(Vector(set), 1, DevPtr(1024L))
      val device = arena.allocate(set.slotBytes)
      val entered = CountDownLatch(1)
      val release = CountDownLatch(1)
      val failOnce = AtomicBoolean(true)
      val drained = AtomicBoolean(false)
      val transfer = new ExpertTransfer:
        def follow(): Unit = ()
        def awaitIdle(): Unit = drained.set(true)
        def arrived(s: DevExperts, e: Int, to: DevPtr): Unit = ()
        def prepare(s: DevExperts, e: Int, offset: Long, bytes: Long): Unit =
          entered.countDown()
          assertWaited(release.await(5, TimeUnit.SECONDS), "the engine waited for the background worker")
          s.copyTo(e, offset, device.asSlice(offset, bytes))
        def upload(to: DevPtr, bytes: Long): Unit =
          if failOnce.getAndSet(false) then throw IllegalStateException("injected copy failure")
        def close(): Unit = ()
      val reports = scala.collection.mutable.ArrayBuffer.empty[String]
      Using.resource(ExpertPromotions(Seq(tier), transfer, reports += _)) { mover =>
        var bytes = 0L
        var published = 0
        def tick(nanos: Long, rate: Double = 1.0): Unit = mover.between(nanos, rate) { (b, n) =>
          bytes += b
          published += n
        }
        def poll(done: => Boolean): Unit =
          val limit = 5.seconds.fromNow
          while !done && limit.hasTimeLeft() do
            tick(0)
            Thread.sleep(1)
          assert(done)
        tier.heat.observe(1, 2)
        tick(40960) // 8192 bytes
        try
          assertWaited(entered.await(5, TimeUnit.SECONDS))
          tick(1_000_000)
          assertEquals(tier.heat.slot(0), None)
          assertEquals(tier.heat.slot(1), None)
        finally release.countDown()
        poll(reports.nonEmpty)
        assert(reports.head.contains("injected copy failure"))
        // Half a byte per pass. No individual grant could start this retry.
        for _ <- 1 to 8192 do tick(10, rate = 0.25)
        poll(bytes > 0)
        assertEquals((bytes, published), (4096L, 0))
        assert(drained.get())
        assertEquals(tier.heat.slot(1), None)
        // The slot is still withdrawn. Even sub-byte grants after a receipt finish it.
        val limit = 5.seconds.fromNow
        while published == 0 && limit.hasTimeLeft() do
          mover.between(1_000_000L, 0.00001) { (b, n) => bytes += b; published += n }
        assert(published > 0)
        assertEquals((bytes, published), (set.slotBytes, 1))
        assertEquals(tier.heat.slot(1), Some(0))
        val expected = arena.allocate(set.slotBytes)
        set.copyTo(1, 0, expected)
        assertEquals(device.mismatch(expected), -1L)
      }
    }
  }

  test("a copy that is sent again brings a down matrix as stored, also where the card had written it anew before the failure") {
    Using.resource(Arena.ofShared()) { arena =>
      val gu = ExpertFixture.quantized("gate_up", IArray(4, 128, 64), GgmlType.Q8_0, 1, arena)
      val set = DevExperts(0, gu, gu, ExpertFixture.quantized("down", IArray(4, 64, 64), GgmlType.Q5_1, 2, arena), 1, fused = true)
      val tier = ExpertTier(Vector(set), 2, DevPtr(0L))
      val card = arena.allocate(2 * set.slotBytes)
      // Stands for the kernel: done twice, it does not give what it gives once.
      def rewrite(slot: MemorySegment): Unit =
        for at <- set.downAt until set.sentBytes do slot.set(ValueLayout.JAVA_BYTE, at, (~slot.get(ValueLayout.JAVA_BYTE, at)).toByte)
      val failOnce = java.util.concurrent.atomic.AtomicBoolean(true)
      val starts = scala.collection.mutable.ArrayBuffer.empty[Long] // of expert 3's pieces
      val transfer = new ExpertTransfer:
        private val host = arena.allocate(set.slotBytes)
        def follow(): Unit = ()
        def awaitIdle(): Unit = ()
        def arrived(s: DevExperts, e: Int, to: DevPtr): Unit = rewrite(card.asSlice(to.address, s.slotBytes))
        def prepare(s: DevExperts, e: Int, offset: Long, bytes: Long): Unit =
          if e == 2 && failOnce.getAndSet(false) then throw IllegalStateException("injected copy failure")
          if e == 3 then starts += offset
          s.copyTo(e, offset, host.asSlice(0L, bytes))
        def upload(to: DevPtr, bytes: Long): Unit = MemorySegment.copy(host, 0L, card, to.address, bytes)
        def close(): Unit = ()
      val reports = scala.collection.mutable.ArrayBuffer.empty[String]
      Using.resource(ExpertPromotions(Seq(tier), transfer, reports += _)) { mover =>
        tier.heat.observe(3, 9)
        tier.heat.observe(2, 5)
        var published = 0
        def grant(nanos: Long): Unit = mover.between(nanos, 1.0)((_, n) => published += n)
        // The first grant ends within expert 3's down matrix. The next has the rest of it, and then expert 2, which fails.
        grant(((set.downAt + 100) / ExpertPromotions.Share).toLong)
        val limit = System.nanoTime() + 5_000_000_000L
        while published < 2 && System.nanoTime() < limit do
          grant(1_000_000_000_000L)
          Thread.sleep(1)
        assertEquals((published, reports.size, starts.size), (2, 1, 3))
        assert(starts(1) > set.downAt && starts(1) < set.sentBytes, clues(starts))
        // The card had written the down matrix anew, so all of it is sent again, not only its last piece.
        assert(starts(2) <= set.downAt, clues(starts))
        for e <- Seq(3, 2) do
          val expected = arena.allocate(set.slotBytes)
          set.copyTo(e, 0L, expected)
          rewrite(expected)
          val slot = card.asSlice(tier.heat.slot(e).get * set.slotBytes, set.sentBytes)
          assertEquals(slot.mismatch(expected.asSlice(0L, set.sentBytes)), -1L, clues(e))
      }
    }
  }

  test("persistent setup and worker errors stop copies once and keep serving passes") {
    import scala.concurrent.duration.*
    Using.resource(Arena.ofShared()) { arena =>
      val t = ExpertFixture.quantized("expert", IArray(3, 64, 64), GgmlType.Q8_0, 1, arena)
      val set = DevExperts(0, t, t, t, 1)
      for (setup, drains) <- Seq((false, true), (true, true), (false, false)) do
        val busy = java.util.concurrent.atomic.AtomicBoolean()
        val tier = ExpertTier(Vector(set), 1, DevPtr(1024L))
        tier.heat.observe(1, 2)
        val reports = scala.collection.mutable.ArrayBuffer.empty[String]
        val transfer = new ExpertTransfer:
          def follow(): Unit = if setup then throw CudaError("event")
          def awaitIdle(): Unit =
            if !drains then throw CudaError("stream still busy")
            busy.set(false)
          def arrived(s: DevExperts, e: Int, to: DevPtr): Unit = ()
          def prepare(s: DevExperts, e: Int, offset: Long, bytes: Long): Unit = ()
          def upload(to: DevPtr, bytes: Long): Unit =
            busy.set(true)
            throw CudaError("copy")
          def close(): Unit = ()
        Using.resource(ExpertPromotions(Seq(tier), transfer, reports += _)) { mover =>
          // One failed piece and an unsent tail share the same slot.
          val grant = (tier.bytes / 2 / ExpertPromotions.Share).ceil.toLong
          def pass(): Unit = mover.between(grant, 1.0)((_, _) => fail("published failed transfer"))
          val limit = 5.seconds.fromNow
          while !reports.exists(_.contains("stopping")) && limit.hasTimeLeft() do
            pass()
            Thread.sleep(1)
          (1 to 10).foreach(_ => pass())
          val (errors, attempts) = reports.partition(_.contains("could not drain"))
          assertEquals(errors.size, if drains then 0 else 1)
          assertEquals(attempts.size, 3)
          assertEquals(reports.count(_.contains("stopping")), 1)
          assertEquals(tier.heat.slot(1), None)
          assertEquals(tier.heat.slot(0), None)
          assertEquals(tier.heat.claim(1, _ => false), Option.when(drains)(0))
          assertEquals(busy.get(), !drains)
          assertEquals(tier.heat.claim(2, _ => false), None)
        }
    }
  }

  test("abandoned promotions let their experts enter through foreground admission") {
    Using.resource(Arena.ofShared()) { arena =>
      val t = ExpertFixture.quantized("expert", IArray(5, 32, 32), GgmlType.Q8_0, 1, arena)
      val set = DevExperts(0, t, t, t, 1)
      val tier = ExpertTier(Vector(set), 3, DevPtr(1024L))
      tier.heat.observe(3, 4)
      tier.heat.observe(4, 2)
      val transfer = new ExpertTransfer:
        def follow(): Unit = throw CudaError("injected event failure")
        def awaitIdle(): Unit = ()
        def arrived(s: DevExperts, e: Int, to: DevPtr): Unit = ()
        def prepare(s: DevExperts, e: Int, offset: Long, bytes: Long): Unit = ()
        def upload(to: DevPtr, bytes: Long): Unit = fail("submitted a transfer after a failed event")
        def close(): Unit = ()
      Using.resource(ExpertPromotions(Seq(tier), transfer, _ => ())) { mover =>
        // The first grant withdraws two experts. The retries only reach the first.
        for nanos <- Seq(30L, 20L, 20L).map(_ * tier.bytes) do
          mover.between(nanos, 1.0)((_, _) => fail("published a failed transfer"))
        assertEquals(tier.heat.slot(3), None)
        assertEquals(tier.heat.slot(4), None)
        // Admit the cooler expert first so the hotter one can replace it if necessary.
        for expert <- Seq(4, 3) do
          var copied = Option.empty[Int]
          tier.heat.admit(expert, 1, 1.0, tier.priorMisses, canStage = false, held = _ => false)(slot => copied = Some(slot))
          assert(copied.nonEmpty, clues(expert))
          assertEquals(tier.heat.slot(expert), copied)
      }
    }
  }

  test("exact partial pools budget a reusable expert even with zero resident slots") {
    val sizes = Seq(ExpertPools.Size(64, 8, 2), ExpertPools.Size(256, 16, 4))
    def plan(spare: Long, cap: Long) = ExpertPools.exact(sizes, Footprint.ScratchReserve + 100 + spare, 100, Some(cap))
    assertEquals(plan(1024, 0), ExpertPools.Partial(Seq(0, 0), 256L))
    assert(plan(1024, 768).slots.sum > 0)
    intercept[IllegalArgumentException](plan(255, 1024))
  }

  test("placement charges the rewrite once and prices CPU work in bytes of the uploaded slot") {
    val gu = ExpertFixture.quantized("gate_up", IArray(4, 64, 32), GgmlType.Q8_0, 1)
    val down = ExpertFixture.quantized("down", IArray(4, 32, 32), GgmlType.Q5_1, 2)
    val set = DevExperts(0, gu, gu, down, 1, fused = true)
    val tier = ExpertTier(Vector(set), 1, DevPtr(1024))
    var now = 0L
    val transfer = new ExpertTransfer:
      def follow(): Unit = ()
      def awaitIdle(): Unit = ()
      def arrived(s: DevExperts, e: Int, to: DevPtr): Unit = ()
      def prepare(s: DevExperts, e: Int, offset: Long, bytes: Long): Unit = now += 900
      def upload(to: DevPtr, bytes: Long): Unit = now += 100
      def close(): Unit = ()
    Using.resource(ExpertPromotions(Seq(tier), transfer)) { mover =>
      val rates = mover.measure(tier.layers, tier.at(0), _ => (), () => now)
      val stored = (gu.data.byteSize() + down.data.byteSize()) / set.count
      assertEquals((rates.link, rates.foreground, set.slotRate(stored.toDouble)), (set.slotBytes / 100.0, set.slotBytes / 1000.0, set.slotBytes.toDouble))
    }
  }
