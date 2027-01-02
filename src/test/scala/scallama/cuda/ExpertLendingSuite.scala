package scallama.cuda

import scallama.assertWaited
import java.util.concurrent.{CountDownLatch, TimeUnit}
import scala.collection.mutable
import scala.util.Using
import scallama.ExpertFixture
import scallama.gguf.GgmlType

/** Processor only. What the workspace beside a partial pool lends to experts, and gets back. */
class ExpertLendingSuite extends munit.FunSuite with DeviceBlocksFixture:
  private def workspace(bytes: Long) = ExpertWorkspace(DevPtr(4096), bytes)
  private lazy val tensor = ExpertFixture.quantized("experts", IArray(16, 32, 32), GgmlType.Q8_0, 1)
  private def layer(id: Int) = DevExperts(id, tensor, tensor, tensor, 2)

  /** One tier with `pool` slots of its own beside a workspace of `lent` slots. */
  private final class Pool(pool: Int, lent: Int, copy: (DevPtr, DevPtr) => Unit = (_, _) => (), cap: Long = Long.MaxValue,
      synchronize: () => Unit = () => ()):
    val set = layer(0)
    val slot = Math.ceilDiv(set.slotBytes, 256L) * 256L
    val tier = ExpertTier(Vector(set), pool, DevPtr(1L << 40))
    val space = workspace(256 + lent * slot)
    val synced = mutable.ArrayBuffer.empty[Unit]
    val stopped = mutable.ArrayBuffer.empty[Int]
    var held = 0L
    val lending = ExpertLending(space, Seq(tier), gone => stopped ++= (0 until pool + 2 * lent).filter(gone(tier, _)),
      (from, to, bytes) => { assertEquals(bytes, set.slotBytes); copy(from, to) }, () => { synced += (()); synchronize() }, () => cap - held, held += _)
    def heat(scores: (Int, Double)*): Unit = scores.foreach((e, s) => tier.heat.observe(e, s))
    def here: Set[Int] = (0 until set.count).filter(tier.find(set, _).isDefined).toSet
    def fill(): Int = tier.fill(_ => ())
    def quiet(passes: Int = ExpertLending.Calm): Unit = (1 to passes).foreach(_ => lending.passed())

  test("a workspace that lends grants every range where one that does not lend grants it") {
    for seed <- 1 to 40 do
      val random = scala.util.Random(seed)
      val (plain, lending) = (workspace(256 * 1000), workspace(256 * 1000))
      val lent = mutable.Map.empty[Long, Long]
      lending.borrowing(_.foreach(at => assert(lent.remove(at.address).isDefined, "a range came back that was not lent")))
      val live = mutable.Map.empty[Long, Long]
      for step <- 1 to 300 do random.nextInt(5) match
        case 0 | 1 =>
          val bytes = 1L + random.nextInt(256 * (if random.nextInt(8) == 0 then 400 else 30))
          def ask(w: ExpertWorkspace) = scala.util.Try(w.take(bytes)).toOption.map(_.address)
          val (expected, found) = (ask(plain), ask(lending))
          assertEquals(found, expected, clues(seed, step, bytes))
          found.foreach { at =>
            val end = at + Math.ceilDiv(bytes, 256L) * 256L
            assert(lent.forall((from, size) => from >= end || from + size <= at), clues(seed, step))
            live(at) = end - at
          }
        case 2 if live.nonEmpty =>
          val at = live.keys.toVector.sorted.apply(random.nextInt(live.size))
          live.remove(at)
          Seq(plain, lending).foreach(_.giveBack(DevPtr(at)))
        case _ =>
          val slot = 256L * (1 + random.nextInt(9))
          lending.lend(256L * random.nextInt(500))(left => Option.when(slot <= left)(slot))(identity) { (bytes, at) =>
            assert((lent ++ live).forall((from, size) => from >= at.address + bytes || from + size <= at.address), clues(seed, step))
            lent(at.address) = bytes
          }
        assertEquals(lending.free, plain.free)
        assertEquals(lending.unused.unlent, plain.free - lent.values.sum)
  }

  test("a cache that grows into lent memory drives out the coldest experts, wherever they lie") {
    val moves = mutable.ArrayBuffer.empty[(DevPtr, DevPtr)]
    val pool = Pool(pool = 2, lent = 6, copy = (from, to) => moves += from -> to)
    pool.heat((0 until 16).map(e => e -> (if e < 2 then 1.0 + e else 100.0 - e))*)
    pool.lending.lend(Long.MaxValue)
    assertEquals((pool.fill(), pool.tier.slots, pool.held), (6, 8, 6 * pool.set.slotBytes))
    val before = pool.here
    // The pool's own two hold the coldest of all that are here.
    assertEquals(before, (0 to 7).toSet)
    pool.space.take(2 * pool.slot)
    assertEquals(pool.here, (2 to 7).toSet)
    assertEquals((moves.size, pool.synced.size, pool.stopped.size), (2, 1, 2))
    assertEquals((pool.tier.slots, pool.held), (6, 4 * pool.set.slotBytes))
    // Every expert that is here has a slot of its own, none of them in what was taken.
    val places = pool.here.toSeq.flatMap(pool.tier.find(pool.set, _))
    assertEquals(places.distinct.size, 6)
    assert(places.forall(at => at.address >= 4096 + 256 + 2 * pool.slot), clues(places))
    pool.space.take(4 * pool.slot)
    assertEquals(pool.here, Set(2, 3))
    assertEquals(pool.tier.slots, 2)
  }

  test("a pool that lends and gives back for hours, with copies dropped on the way, keeps as many slots as it has memory") {
    val pool = Pool(pool = 2, lent = 6)
    pool.heat((0 until 16).map(e => e -> (20.0 - e))*)
    for round <- 1 to 100 do
      pool.lending.lend(Long.MaxValue)
      assertEquals(pool.tier.slots, 8)
      // Two copies into the pool are under way: one goes on, the other is dropped with its slot.
      val moves = Seq.fill(2)(pool.tier.heat.candidate.map { move => pool.tier.heat.withdraw(move); move }).flatten
      assertEquals(moves.size, 2, clues(round))
      val taken = pool.space.take(3 * pool.slot)
      moves.foreach(move => if pool.tier.has(move.slot) then pool.tier.heat.publish(move) else pool.tier.heat.abandon(move))
      pool.space.giveBack(taken)
      pool.lending.lend(Long.MaxValue)
      pool.fill()
      assertEquals((pool.tier.slots, pool.here.size), (8, 8), clues(round))
      pool.space.giveBack(pool.space.take(6 * pool.slot))
      // Another expert becomes the hottest, so the next round has something to move.
      pool.heat((round % 16) -> 50.0 * round, ((round + 7) % 16) -> 49.0 * round)
  }

  test("a slot that was claimed for an expert on its way goes with its memory, and the expert competes again") {
    val pool = Pool(pool = 1, lent = 2)
    pool.heat((0 until 4).map(e => e -> (10.0 - e))*)
    pool.lending.lend(Long.MaxValue)
    pool.fill()
    val claimed = pool.tier.heat.claim(3, _ => false).get
    assertEquals(claimed, 2, "the slot of the coldest expert, in lent memory")
    // The layer's first operand takes all lent memory, and the layer begins again.
    pool.space.take(2 * pool.slot)
    assert(!pool.tier.has(claimed))
    pool.tier.heat.spoiled(3, claimed, pool.tier.has(claimed))
    assertEquals((pool.here, pool.tier.slots), (Set(0), 1))
    assertEquals(pool.tier.heat.claim(3, _ => false), Some(0), "only the pool's own slot is left")
    pool.tier.heat.filled(3, 0)
    assertEquals(pool.here, Set(3))
  }

  test("memory is lent again once no allocation touched it for a while, and only what stayed unused") {
    val pool = Pool(pool = 1, lent = 8)
    pool.lending.lend(Long.MaxValue)
    pool.space.calm(): Unit
    val first = pool.space.take(4 * pool.slot)
    val second = pool.space.take(4 * pool.slot)
    assertEquals(pool.tier.slots, 1)
    pool.space.giveBack(first)
    pool.quiet(ExpertLending.Calm - 1)
    // A cache that comes and goes within the window keeps its place in the memory.
    val passing = pool.space.take(3 * pool.slot)
    pool.space.giveBack(passing)
    pool.quiet(1)
    assertEquals(pool.tier.slots, 1)
    pool.quiet(ExpertLending.Calm - 1)
    pool.space.giveBack(pool.space.take(3 * pool.slot))
    pool.quiet(1)
    assertEquals(pool.tier.slots, 2)
    pool.quiet()
    assertEquals(pool.tier.slots, 5)
    pool.space.giveBack(second)
    pool.quiet(2 * ExpertLending.Calm)
    assertEquals(pool.tier.slots, 9)
  }

  test("lent slots keep to the cap on the expert cache and to the number of experts, each size with the same share") {
    val capped = Pool(pool = 1, lent = 8, cap = 3 * layer(0).slotBytes + 256)
    capped.lending.lend(Long.MaxValue)
    assertEquals(capped.tier.slots, 1 + 3)
    val all = Pool(pool = 10, lent = 20)
    all.lending.lend(Long.MaxValue)
    assertEquals(all.tier.slots, 16)
    val wide = ExpertFixture.quantized("wide", IArray(32, 64, 32), GgmlType.Q8_0, 2)
    val narrow = ExpertFixture.quantized("narrow", IArray(32, 32, 64), GgmlType.Q8_0, 3)
    val tiers = Seq(ExpertTier(Vector(layer(0)), 0, DevPtr.Null), ExpertTier(Vector(DevExperts(1, wide, wide, narrow, 2)), 0, DevPtr.Null))
    val space = workspace(256 + 8 * tiers.map(t => Math.ceilDiv(t.bytes, 256L) * 256L).zip(Seq(1, 2)).map(_ * _).sum)
    ExpertLending(space, tiers, _ => (), (_, _, _) => (), () => (), () => Long.MaxValue, _ => ()).lend(Long.MaxValue)
    assertEquals(tiers.map(_.slots), Seq(8, 16))
  }

  test("memory is worth what its bytes of the hottest experts outside would save a row") {
    val pool = Pool(pool = 2, lent = 2)
    // Two uses a row, of which expert 9 has a half, 8 a quarter and the pool's own the rest.
    pool.heat(0 -> 1.0, 1 -> 1.0, 8 -> 2.0, 9 -> 4.0)
    def worth(slots: Double) = pool.lending.worth((slots * pool.set.slotBytes).toLong, link = 2.0)(pool.tier.heat.outsiders.map(share => pool.set.slotBytes -> share * 200.0).toSeq)
    assertEquals(Seq(0.0, 0.9, 1.0, 1.9, 2.0, 50.0).map(worth(_).savedPerRow), Seq(0.0, 0.0, 100.0, 100.0, 150.0, 150.0))
    assertEquals(worth(1).perByte, 0.5)
  }

  test("a copy that fails while memory is given back leaves no expert in it, and the next request has the memory") {
    var failing = true
    var copied = 0
    val pool = Pool(pool = 4, lent = 4, copy = (_, _) =>
      copied += 1
      if failing && copied == 2 then throw CudaError("injected copy failure"))
    pool.heat((0 until 16).map(e => e -> (1.0 + e))*)
    pool.lending.lend(Long.MaxValue)
    pool.fill()
    val before = pool.here
    val failure = intercept[CudaError](pool.space.take(4 * pool.slot))
    assert(failure.getMessage.contains("injected"), failure.getMessage)
    // The first moved, the second found its new slot emptied and lost its old one.
    assertEquals((pool.tier.slots, pool.here.size, pool.synced.size, pool.held), (4, 3, 1, 0L))
    assert(pool.here.subsetOf(before))
    assert(pool.here.flatMap(pool.tier.find(pool.set, _)).forall(_.address >= (1L << 40)))
    failing = false
    assertEquals(pool.space.free, 4 * pool.slot)
    pool.space.take(4 * pool.slot)
    // The empty slot is the first that a promotion fills.
    val move = pool.tier.heat.candidate.get
    assertEquals((move.old, move.fresh), (None, (0 until 16).filterNot(pool.here).max))
  }

  test("a loan being read by a move stays out of reach until a wait succeeds") {
    val moves = mutable.ArrayBuffer.empty[DevPtr]
    var busy = true
    val pool = Pool(pool = 1, lent = 1, copy = (from, _) => moves += from,
      synchronize = () => if busy then throw CudaError("still copying"))
    pool.lending.lend(Long.MaxValue)
    pool.fill()
    pool.heat(1 -> 10.0)
    val source = pool.tier.find(pool.set, 1).get
    assertEquals(intercept[CudaError](pool.space.take(pool.slot)).getMessage, "still copying")
    assertEquals(moves.toSeq, Seq(source))
    intercept[CudaError](pool.space.take(pool.slot))
    intercept[CudaError](pool.space.takeUnlent(pool.slot))
    pool.lending.lend(Long.MaxValue)
    assertEquals(pool.tier.lentSlots, 0)
    busy = false
    assertEquals(pool.space.take(pool.slot), source)
    assertEquals((moves.size, pool.held), (1, 0L))
  }

  test("a pool filled by use gives back the experts used longest ago and keeps the order of the others") {
    val set = layer(0)
    val slot = Math.ceilDiv(set.slotBytes, 256L) * 256L
    val written = mutable.Map.empty[DevPtr, Int]
    val pool = ExpertPool(set.slotBytes, 2, set.count, whole = false, DeviceMemory(Blocks()))((_, e, to) => written(to) = e)
    val space = workspace(256 + 3 * slot)
    ExpertLending(space, Seq(pool), _ => (), (from, to, _) => written(to) = written(from), () => (), () => Long.MaxValue, _ => ()).lend(Long.MaxValue)
    assertEquals((pool.slots, pool.lentSlots), (5, 3))
    (0 until 5).foreach(e => pool.admit(set, e))
    assertEquals(pool.room, 0)
    Seq(0, 3).foreach(e => assert(pool.find(set.key(e)).nonEmpty))
    // Used in the order 1, 2, 4, 0, 3.
    space.take(3 * slot)
    assertEquals(pool.slots, 2)
    def here = (0 until 5).filter(e => pool.find(set.key(e)).exists(written(_) == e))
    assertEquals(here, Seq(0, 3))
    pool.admit(set, 7): Unit
    assertEquals((pool.find(set.key(0)), pool.find(set.key(3)).map(written)), (None, Some(3)))
  }

  test("a layer whose addresses went stale begins again, and memory that grows between layers does not stop it") {
    val pool = Pool(pool = 1, lent = 8)
    pool.lending.lend(Long.MaxValue)
    pool.fill()
    var runs = 0
    ExpertLending.settled {
      runs += 1
      if pool.tier.slots > 5 then pool.space.take(2 * pool.slot): Unit
    }
    assertEquals((runs, pool.tier.slots), (2, 7))
    pool.space.take(2 * pool.slot)
    assertEquals(pool.tier.slots, 5)
  }

  test("a background copy into lent memory ends before the memory is given back, and one still to come is dropped") {
    val tier = ExpertTier(Vector(layer(0)), 0, DevPtr.Null)
    val slot = Math.ceilDiv(tier.bytes, 256L) * 256L
    val space = workspace(256 + 2 * slot)
    val entered = CountDownLatch(1)
    val release = CountDownLatch(1)
    val copies = mutable.ArrayBuffer.empty[(DevPtr, Long)]
    val transfer = new ExpertTransfer:
      def follow(): Unit = ()
      def awaitIdle(): Unit = ()
      def arrived(s: DevExperts, e: Int, to: DevPtr): Unit = ()
      def prepare(s: DevExperts, e: Int, offset: Long, bytes: Long): Unit =
        entered.countDown()
        // Waiting inside assert holds the lock that the requesting thread needs for its own assertion.
        val released = release.await(60, TimeUnit.SECONDS)
        assert(released)
      def upload(to: DevPtr, bytes: Long): Unit = copies += to -> bytes
      def close(): Unit = ()
    Using.resource(ExpertPromotions(Seq(tier), transfer, fail(_))) { mover =>
      var published = 0
      // The copy can only go on once the memory is asked back, and has ended when the ranges are handed on.
      val lending = ExpertLending(space, Seq(tier), gone => { release.countDown(); mover.leave(gone)((_, n) => published += n) }, (_, _, _) => (),
        () => assertEquals(copies.size, 2), () => Long.MaxValue, _ => ())
      lending.lend(Long.MaxValue)
      Seq(3, 5).foreach(e => tier.heat.observe(e, 10.0 - e))
      // One expert and a half are given to the copy thread; the rest of the second waits for a later pass.
      mover.between((1.5 * tier.bytes / ExpertPromotions.Share).ceil.toLong + 1, 1.0)((_, _) => ())
      assertWaited(entered.await(60, TimeUnit.SECONDS))
      assertEquals(copies.size, 0)
      space.take(2 * slot)
      assertEquals((copies.map(_._2).sum, published, tier.slots), (tier.bytes * 3 / 2, 1, 0))
      assertEquals(Seq(3, 5).map(tier.heat.slot), Seq(None, None))
      // Both compete again, and nothing more is copied to where they were to go.
      assertEquals(tier.heat.candidate, None)
      mover.between(tier.bytes * 1000, 1.0)((_, _) => fail("copied into memory that was given back"))
      assertEquals(copies.size, 2)
    }
  }

  test("a full pool leaves operands and stage untouched between passes, and trims again once a slot leaves") {
    val set = layer(0)
    val slot = Math.ceilDiv(set.slotBytes, 256L) * 256L
    val tier = ExpertTier(Vector(set), 2, DevPtr(1L << 40))
    val space = workspace(256 + 20 * slot)
    var trims = 0
    var staged = 0
    val lending = ExpertLending(space, Seq(tier), _ => (), (_, _, _) => (), () => (), () => Long.MaxValue, _ => (),
      stage = _ => staged += 1, trim = () => trims += 1, whole = () => tier.heat.whole)
    lending.lend(Long.MaxValue)
    assertEquals(tier.slots, set.count)
    // There is a slot for each, and most are still empty.
    assert(!space.lentWhole)
    (1 to ExpertLending.Calm).foreach(_ => lending.passed())
    assertEquals((trims, staged), (1, 1))
    tier.fill(_ => ()): Unit
    assert(space.lentWhole)
    (1 to 2 * ExpertLending.Calm).foreach(_ => lending.passed())
    assertEquals((trims, staged), (1, 1))
    val taken = space.take(8 * slot)
    assert(tier.slots < set.count, clues(tier.slots))
    (1 to ExpertLending.Calm).foreach(_ => lending.passed())
    assertEquals((trims, staged), (2, 2))
    space.giveBack(taken)
  }

  test("takeUnlent uses unlent gaps without disturbing lent slots and fails when only lent space fits") {
    val slot = 1024L
    val space = workspace(256 + 6 * slot)
    var left = 0
    space.borrowing(places => left += places.size, () => left == 0)
    space.lend(4 * slot)(n => Option.when(n >= slot)(slot))(identity)((_, _) => ())
    assert(space.lentWhole)
    assertEquals(space.unused.unlent, 2 * slot)
    val a = space.takeUnlent(2 * slot)
    assertEquals((left, space.unused.unlent), (0, 0L))
    val err = intercept[CudaError](space.takeUnlent(slot))
    assert(err.outOfMemory)
    assertEquals(left, 0)
    val b = space.take(slot)
    assertEquals(left, 1)
    assert(!space.lentWhole)
    space.giveBack(a)
    space.giveBack(b)
  }

  test("bounded growth beside borrowing experts steps by BorrowStep instead of doubling empty headroom") {
    import scallama.model.SessionRoom
    val step = SessionRoom.BorrowStep
    assertEquals(SessionRoom.growthSizes(512, 18163, 18163, 144153, 512, step).head, 18432)
    assertEquals(SessionRoom.growthSizes(18432, 18433, 18433, 144153, 512, step).head, 20736)
    assertEquals(SessionRoom.growthSizes(512, 1500, 1500, 8192, 512, step).head, 2048)
    assertEquals(SessionRoom.fitting(18163, 512, 144153), 32768)
    // An eighth at a time from there on: a long answer copies its cache a few times over, not once for every step.
    val sizes = Iterator.iterate(18432)(n => SessionRoom.growthSizes(n, n + 1L, n + 1L, 144153, 512, step).head).takeWhile(_ < 144153).toSeq
    assert(sizes.size < 20 && sizes.map(_.toLong).sum < 9 * 144153L, clues(sizes))
  }
