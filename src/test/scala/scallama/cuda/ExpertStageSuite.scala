package scallama.cuda

import scallama.assertWaited
import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, TimeUnit}
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.ExpertFixture
import scallama.gguf.GgmlType
import java.lang.foreign.Arena

/** Where a pass finds the experts that have no slot, and which come before their layer's turn. No card. */
class ExpertStageSuite extends munit.FunSuite:
  private val count = 8
  private val pass  = Object()

  private final class Sent:
    val items = ConcurrentLinkedQueue[ExpertUploads.Item]()
    def of(set: DevExperts): Seq[Int] = items.asScala.toSeq.filter(_.set eq set).map(_.expert)

  private def withStage(sending: ExpertUploads.Item => Unit = _ => (), area: Long => DevPtr = _ => DevPtr(0L))
                       (run: (IndexedSeq[DevExperts], ExpertStage, Sent) => Unit): Unit =
    Using.resource(Arena.ofShared()) { arena =>
      val t    = ExpertFixture.quantized("expert", IArray(count, 32, 32), GgmlType.Q8_0, 1, arena)
      val sets = (0 until 3).map(DevExperts(_, t, t, t, 1))
      val sent = Sent()
      Using.resource(ExpertStage(area, { group =>
        group.foreach { item => sending(item); sent.items.add(item) }
      }))(run(sets, _, sent))
    }

  private def bytes(set: DevExperts) = count * set.slotBytes
  private def apart(set: DevExperts, places: Iterable[DevPtr]): Boolean =
    val at = places.map(_.address).toSeq.sorted
    at.forall(p => p >= 0 && p + set.slotBytes <= bytes(set)) && at.zip(at.drop(1)).forall((a, b) => b - a >= set.slotBytes)
  private def settled(sent: Sent, set: DevExperts, n: Int): Unit =
    val limit = System.nanoTime() + 10_000_000_000L
    while sent.of(set).size < n && System.nanoTime() < limit do Thread.sleep(1)
    assertEquals(sent.of(set).size, n)

  test("the batches of a layer share what one of them brought") {
    withStage() { (sets, stage, sent) =>
      val first = stage.addresses(pass, sets(0), Seq(1, 4), bytes(sets(0)), None)
      val later = stage.addresses(pass, sets(0), Seq(4, 6), bytes(sets(0)), None)
      assertEquals((first.staged, later.staged, first.at(4)), (2, 1, later.at(4)))
      assert(apart(sets(0), Set(first.at(1), first.at(4), later.at(6))))
      assertEquals(sent.of(sets(0)), Seq(1, 4, 6))
      // Another pass finds nothing of it.
      assertEquals(stage.addresses(Object(), sets(0), Seq(4), bytes(sets(0)), None).staged, 1)
    }
  }

  test("experts begin where the kernels can load them, from both ends of a memory of any size") {
    withStage() { (sets, stage, _) =>
      for (odd, set) <- Seq(4, 8, 12).zip(sets) do // a layer after another begins at the other end
        val here = stage.addresses(pass, set, Seq(0, 1, 2), bytes(set) + odd, None)
        assert(here.at.values.forall(_.address % DevExperts.LoadBoundary == 0), clues(odd, here))
    }
  }

  test("layers that lack nothing take no memory, and the first expert that is staged takes it") {
    var taken = 0
    withStage(area = { _ => taken += 1; DevPtr(0L) }) { (sets, stage, _) =>
      // A start asks in this way for every expert, where each of them has a slot.
      for set <- sets; _ <- 0 until count do
        assertEquals(stage.addresses(pass, set, Nil, bytes(set), None), ExpertStage.Placed(Map.empty, 0, 0, 0L))
      // The next layer lacks some, but nothing comes early beside a layer that lacks nothing.
      stage.addresses(pass, sets(0), Nil, bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(7, 5), of = 2))): Unit
      assertEquals(taken, 0)
      assertEquals(stage.addresses(pass, sets(1), Seq(5), bytes(sets(1)), None).staged, 1)
      assertEquals(taken, 1)
    }
  }

  test("the likeliest experts of the next layer come early, beside those of the layer at hand") {
    withStage() { (sets, stage, sent) =>
      // The layer uses three of the four experts it lacks: three quarters of what the next one lacks come early.
      val here = stage.addresses(pass, sets(0), Seq(0, 1, 2), bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(7, 5, 3, 1), of = 4)))
      settled(sent, sets(1), 3)
      assertEquals(sent.of(sets(1)), Seq(7, 5, 3))
      val next = stage.addresses(pass, sets(1), Seq(1, 5, 7), bytes(sets(1)), None)
      assertEquals((next.staged, next.early), (1, 3))
      assertEquals(sent.of(sets(1)), Seq(7, 5, 3, 1))
      assert(apart(sets(1), here.at.values ++ Seq(next.at(5), next.at(7))), clues(here, next))
    }
  }

  test("experts that came early for a layer that lacked none of them are not counted for the one after it") {
    withStage() { (sets, stage, sent) =>
      stage.addresses(pass, sets(0), Seq(0), bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(7, 5, 3), of = 1))): Unit
      settled(sent, sets(1), 3)
      val after = stage.addresses(pass, sets(2), Seq(1), bytes(sets(2)), None)
      assertEquals((after.staged, after.early, after.bytes), (1, 0, 4 * sets(0).slotBytes))
    }
  }

  test("a layer that lacks more than its end holds takes the room of what came early") {
    withStage() { (sets, stage, sent) =>
      stage.addresses(pass, sets(0), Seq(0, 1), bytes(sets(0)), Some(ExpertStage.Next(sets(1), 0 until count, of = 2)))
      settled(sent, sets(1), count - 2)
      val all = stage.addresses(pass, sets(0), 0 until count, bytes(sets(0)), None)
      assert(apart(sets(0), all.at.values) && all.at.size == count)
      assertEquals(stage.addresses(pass, sets(1), Seq(3), bytes(sets(1)), None).staged, 1, "its memory was taken")
    }
  }

  test("a layer's turn does not wait for experts that are not on their way yet") {
    val begun = CountDownLatch(1)
    val go = CountDownLatch(1)
    withStage(item => if item.set.id == 1 && item.expert >= 4 then { begun.countDown(); assertWaited(go.await(10, TimeUnit.SECONDS)) }) { (sets, stage, sent) =>
      stage.addresses(pass, sets(0), Seq(0), bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(4, 5, 6, 7, 0, 1, 2), of = 1)))
      assertWaited(begun.await(10, TimeUnit.SECONDS))
      go.countDown()
      // Whatever was begun has arrived whole, and the rest comes only if it is asked for.
      val next = stage.addresses(pass, sets(1), Seq(4, 2), bytes(sets(1)), None)
      assertEquals(next.at.keySet, Set(4, 2))
      assertEquals(sent.of(sets(1)).count(_ == 2), 1)
    }
  }

  test("what is written into the memory for another purpose is not taken for the experts that were there") {
    withStage() { (sets, stage, sent) =>
      stage.addresses(pass, sets(0), Seq(2), bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(2, 3), of = 1)))
      settled(sent, sets(1), 2)
      stage.addresses(pass, sets(1), Seq(2, 3), bytes(sets(1)), None)
      stage.cleared(bytes(sets(1))): Unit
      assertEquals(stage.addresses(pass, sets(1), Seq(2, 3), bytes(sets(1)), None).staged, 2)
    }
  }

  test("the stage's memory goes once what is on its way there has ended, and nothing is found in it after that") {
    val begun = CountDownLatch(1)
    val go = CountDownLatch(1)
    // No assertion on the thread that waits: another one's would wait for it.
    withStage(item => if item.set.id == 1 && item.expert == 4 then { begun.countDown(); go.await() }) { (sets, stage, sent) =>
      stage.addresses(pass, sets(0), Seq(0), bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(4, 5, 6, 7, 1, 2, 3), of = 1)))
      val under = begun.await(10, TimeUnit.SECONDS)
      val forgetting = Thread.ofPlatform().start(() => stage.forget())
      val early = forgetting.join(java.time.Duration.ofMillis(50))
      go.countDown()
      assertWaited(under && !early && forgetting.join(java.time.Duration.ofSeconds(10)), clues(under, early))
      val copied = sent.items.size
      Thread.sleep(50)
      assertEquals(sent.items.size, copied, "a copy came after the memory was given up")
      assertEquals(stage.addresses(pass, sets(0), Seq(0), bytes(sets(0)), None).staged, 1, "it is not there any more")
      assertEquals(stage.addresses(pass, sets(1), Seq(4), bytes(sets(1)), None).staged, 1)
    }
  }

  test("an expert that failed to come early is brought when its layer asks, and no other pass hears of it") {
    val broken = java.util.concurrent.atomic.AtomicInteger(1)
    withStage(item => if item.set.id == 1 && broken.getAndDecrement() > 0 then throw IllegalStateException("copy failed")) { (sets, stage, _) =>
      def early() = stage.addresses(Object(), sets(0), Seq(0), bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(1), of = 1)))
      early(): Unit
      // The next layer lacked nothing, and the pass ended. Another one begins.
      assertEquals(stage.addresses(pass, sets(0), Seq(0), bytes(sets(0)), Some(ExpertStage.Next(sets(1), Seq(1), of = 1))).staged, 1)
      val limit = System.nanoTime() + 10_000_000_000L
      while broken.get() > 0 && System.nanoTime() < limit do Thread.sleep(1)
      val next = stage.addresses(pass, sets(1), Seq(1), bytes(sets(1)), None)
      assertEquals(next.staged + next.early, 1)
      // Where it fails again, the pass that needs it fails, and the next one is served.
      broken.set(1)
      intercept[IllegalStateException](stage.addresses(Object(), sets(1), Seq(1), bytes(sets(1)), None))
      assertEquals(stage.addresses(Object(), sets(1), Seq(1), bytes(sets(1)), None).staged, 1)
    }
  }

  test("a stage whose high end starts on another format's size keeps each expert on its load boundary") {
    Using.resource(Arena.ofShared()) { arena =>
      val count = 6
      val shape = IArray(count, 256, 256)
      val q4 = ExpertFixture.quantized("gate", shape, GgmlType.Q4_K, 1, arena)
      val up = ExpertFixture.quantized("up", shape, GgmlType.Q4_K, 2, arena)
      val down = ExpertFixture.quantized("down", shape, GgmlType.IQ3_S, 3, arena)
      val nvGate = ExpertFixture.quantized("nv_gate", shape, GgmlType.NVFP4, 4, arena)
      val nvUp = ExpertFixture.quantized("nv_up", shape, GgmlType.NVFP4, 5, arena)
      val nvDown = ExpertFixture.quantized("nv_down", shape, GgmlType.NVFP4, 6, arena)
      val mixed = DevExperts(0, q4, up, down, 1)
      val nvfp4 = DevExperts(1, nvGate, nvUp, nvDown, 1)
      val extent = Seq(mixed, nvfp4).map(s => count * s.slotBytes).max
      Using.resource(ExpertStage(_ => DevPtr(0L), _ => ())) { stage =>
        val placed = stage.addresses(pass, mixed, 0 until count, extent, None)
        assert(placed.at.values.forall(_.address % 16 == 0), clues(placed.at.values.map(_.address).toSeq))
      }
    }
  }
