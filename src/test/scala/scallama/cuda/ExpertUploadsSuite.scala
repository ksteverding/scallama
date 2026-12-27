package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import scala.collection.mutable
import scala.util.Using
import scallama.ExpertFixture
import scallama.gguf.GgmlType

/** Experts gathered and copied piece by piece, onto a card that is a piece of host memory. */
class ExpertUploadsSuite extends munit.FunSuite:
  private val (count, dim, hidden) = (6, 1024, 1024)

  /** @param copying called before each copy with how many went before */
  private def withUploads(copying: Int => Unit)(run: (DevExperts, MemorySegment, ExpertUploads) => Unit): Unit =
    Using.resource(Arena.ofShared()) { arena =>
      def matrix(name: String, rows: Int, cols: Int, t: GgmlType, seed: Int) = ExpertFixture.quantized(name, IArray(count, rows, cols), t, seed, arena)
      val set = DevExperts(0, matrix("gate", hidden, dim, GgmlType.Q4_K, 1), matrix("up", hidden, dim, GgmlType.Q4_K, 2), matrix("down", dim, hidden, GgmlType.Q6_K, 3), used = 2)
      val card = arena.allocate(count * set.slotBytes)
      val copies = mutable.ArrayBuffer.empty[Long]
      def copy(to: DevPtr, from: MemorySegment): Unit =
        copying(copies.size)
        copies += from.byteSize()
        MemorySegment.copy(from, 0L, card, to.address, from.byteSize())
      Using.resource(ExpertUploads(ExpertCache.PinnedBuffer(arena.allocate(_), _ => ()), ExpertUploads.Link.direct(copy)))(run(set, card, _))
    }

  private def items(set: DevExperts) = (0 until count).map(e => ExpertUploads.Item(set, e, DevPtr((count - 1 - e) * set.slotBytes)))
  private def arrived(set: DevExperts, card: MemorySegment): Boolean = (0 until count).forall { e =>
    val whole = MemorySegment.ofArray(new Array[Byte](set.slotBytes.toInt))
    set.copyTo(e, 0L, whole)
    whole.mismatch(card.asSlice((count - 1 - e) * set.slotBytes, set.slotBytes)) == -1
  }

  test("experts of several pieces, more than the ring holds, arrive byte for byte") {
    withUploads(_ => ()) { (set, card, uploads) =>
      assert(set.slotBytes > ExpertUploads.PieceBytes && count * set.slotBytes > ExpertUploads.Slots * ExpertUploads.PieceBytes)
      for _ <- 1 to 20 do
        card.fill(0)
        uploads.send(items(set))
        assert(arrived(set, card))
    }
  }

  test("a copy that fails is reported once the helpers have let go of the ring, and the next upload is whole") {
    val broken = mutable.Set(5)
    withUploads(at => if broken.remove(at) then throw IllegalStateException("copy failed")) { (set, card, uploads) =>
      assertEquals(intercept[IllegalStateException](uploads.send(items(set))).getMessage, "copy failed")
      uploads.send(items(set))
      assert(arrived(set, card))
    }
  }

  for fault <- Seq("mark", "settle", "finish") do
    test(s"a failed $fault keeps pinned bytes intact until the link reads them") {
      Using.resource(Arena.ofShared()) { arena =>
        val tensor = ExpertFixture.quantized("experts", IArray(ExpertUploads.Slots + 1, 32, 32), GgmlType.Q8_0, 1, arena)
        val set = DevExperts(0, tensor, tensor, tensor, 1)
        val batch = (0 until set.count).map(e => ExpertUploads.Item(set, e, DevPtr(e * set.slotBytes)))
        val card = arena.allocate(set.count * set.slotBytes)
        val pending = mutable.ArrayBuffer.empty[(DevPtr, MemorySegment)]
        var blocked = true
        def check(step: String): Unit = if blocked && step == fault then throw CudaError(step)
        val link = new ExpertUploads.Link:
          def copy(to: DevPtr, from: MemorySegment): Unit = pending += to -> from
          def arrived(item: ExpertUploads.Item): Unit = ()
          def mark(at: Int): Unit = check("mark")
          def settle(at: Int): Unit = check("settle")
          def finish(): Unit =
            check("finish")
            pending.foreach((to, from) => MemorySegment.copy(from, 0L, card, to.address, from.byteSize()))
            pending.clear()
          def close(): Unit = ()
        Using.resource(ExpertUploads(ExpertCache.PinnedBuffer(arena.allocate(_), _ => ()), link)) { uploads =>
          // The first slot would be written again on wraparound, or on the next call after a failed finish.
          val first = if fault == "finish" then batch.take(1) else batch
          assertEquals(intercept[CudaError](uploads.send(first)).getMessage, fault)
          val next = batch.slice(1, 2)
          if fault == "finish" then intercept[CudaError](uploads.send(next)): Unit
          blocked = false
          uploads.send(next)
          val expected = arena.allocate(set.slotBytes)
          for e <- 0 to 1 do
            set.copyTo(e, 0L, expected)
            assertEquals(card.asSlice(e * set.slotBytes, set.slotBytes).mismatch(expected), -1L, clues(e))
        }
      }
    }
