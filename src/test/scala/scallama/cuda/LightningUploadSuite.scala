package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import scala.util.Using
import scallama.ExpertFixture
import scallama.gguf.GgmlType.{Q5_0, Q8_0}
import scallama.gguf.{Recode, TensorInfo}

class LightningUploadSuite extends munit.FunSuite:
  private val (count, dim, hidden) = (3, 96, 160)
  private val bytes = Q8_0.byteSize(dim.toLong * hidden)

  /** Expand the entire tensors first, then take the two matrices of each expert. */
  private def reference(source: Seq[TensorInfo], arena: Arena): Seq[MemorySegment] =
    val matrices = source.map(t => Recode(t, _ == Q8_0, arena).data)
    Seq.tabulate(count) { e =>
      val slot = arena.allocate(2 * bytes)
      for (data, i) <- matrices.zipWithIndex do MemorySegment.copy(data, e * bytes, slot, i * bytes, bytes)
      slot
    }

  for downType <- Seq(Q5_0, Q8_0) do
    test(s"Lightning assembles Q5_0 up and $downType down as two exact Q8_0 matrices from mapped and pinned bytes") {
      Using.resource(Arena.ofShared()) { arena =>
        val up = ExpertFixture.quantized("ffn_up_exps.weight", IArray(count, hidden, dim), Q5_0, 71, arena)
        val down = ExpertFixture.quantized("ffn_down_exps.weight", IArray(count, dim, hidden), downType, 72, arena)
        val source = Seq(up, down)
        val expected = reference(source, arena)
        val choice = DevExperts.Choice(IArray(0.25f, 0f, -0.125f), DevPtr.Null)
        val set = DevExperts(0, up, up, down, 2, choice = Some(choice), ungated = true, uncapped = true)
        assertEquals(Seq(set.gate.tpe, set.up.tpe, set.down.tpe), Seq(Q8_0, Q8_0, Q8_0))
        assertEquals(set.gateBytes, 0L)
        assertEquals(set.upAt, 0L)
        assertEquals(set.downAt, bytes)
        assertEquals(set.slotBytes, 2 * bytes)
        assertEquals(set.sentBytes, set.slotBytes)
        assert(!set.rewritten.exists(_.onCard))
        val files = source.map(_.data.byteSize()).sum
        assertEquals(set.storedBytes, files)
        val read = PinnedExperts.reading(Seq(set), files, onCard = set.slotBytes)
        assertEquals(read.after(pinned = 0L), (count - 1) * (files / count))
        assertEquals(set.direct.map(_.tpe), Seq(Q5_0, downType))
        assertEquals(set.direct.map(_.data.address()), source.map(_.data.address()))

        def check(buffers: Seq[MemorySegment]): Unit =
          val host = set.onHost
          assert(host.gate.eq(host.up) && host.ungated && host.uncapped)
          assertEquals(host.matrices.map(_.tpe), Seq(Q5_0, downType))
          assertEquals(host.matrices.map(_.data.address()), buffers.map(_.address()))
          for e <- expected.indices do
            assert(set.pieces(e).isEmpty, clues(e, set.isPinned))
            // A 113-byte copy crosses the matrix boundary and splits Q8_0 blocks.
            for step <- Seq(set.slotBytes, 113L) do
              val slot = arena.allocate(set.slotBytes).fill(0x55.toByte)
              for at <- 0L until set.slotBytes by step do
                set.copyTo(e, at, slot.asSlice(at, step.min(set.slotBytes - at)))
              assertEquals(slot.mismatch(expected(e)), -1L, clues(e, step, set.isPinned))

        val original = source.map(_.data)
        check(original)
        val pinned = original.map(data => arena.allocate(data.byteSize(), 64).copyFrom(data))
        val copies = original.map(_.address()).zip(pinned).toMap
        set.pin(data => copies(data.address()))
        // A read from the original after pinning must be visible even for the Q8_0 down matrix.
        original.foreach(data => data.fill(0.toByte): Unit)
        check(pinned)
      }
    }
