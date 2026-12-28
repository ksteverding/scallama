package scallama.cpu

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.loop
import scala.annotation.tailrec

/** In one 256-weight block, two adjacent SIMD lanes hold the two halves of 16 columns each
  * of every group of 32. The sixteen signed Q6 scales fit in two eight-byte vectors.
  */
private[cpu] object ExpertPacking:
  val i16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private val byte = ValueLayout.JAVA_BYTE
  // A layout made inside the loop is looked up in the JDK's table of accessors at every read.
  private val i32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  // Prepared Q4 packs 128 bytes of codes, 16 of scales and minima and two half floats.
  // Prepared Q6 packs 192 bytes of codes, 16 of scales and one half float.
  inline val Q4Bytes = 128 + 16 + 4
  inline val Q6Bytes = 192 + 16 + 2
  inline def stride(kind: GgmlType): Int = if kind == GgmlType.Q4_K then Q4Bytes else Q6Bytes

  def blocks(t: TensorInfo, from: Long, count: Long, dest: MemorySegment): Unit =
    require(QuantizedInput.supported(t))
    val size = stride(t.tpe)
    require(dest.byteSize() >= count * size)
    @tailrec def copy(block: Long): Unit = if block < count then
      val src = (from + block) * t.tpe.blockBytes
      val dst = block * size
      if t.tpe == GgmlType.Q4_K then four(t.data, src, dest, dst) else six(t.data, src, dest, dst)
      copy(block + 1)
    copy(0)

  private def four(s: MemorySegment, b: Long, dst: MemorySegment, to: Long): Unit =
    loop(8) { g =>
      dst.set(byte, to + 128 + g, Dequant.scaleK4(s, b + 4, g).toByte)
      dst.set(byte, to + 136 + g, Dequant.minK4(s, b + 4, g).toByte)
      loop(2) { side =>
        val lane = 2 * g + side
        loop(4) { k =>
          val offset = b + 16 + g / 2 * 32 + side * 16 + k * 4
          val v = s.get(i32, offset) >>> ((g & 1) * 4)
          val packed = (v & 15) | ((v >>> 4) & 0xf0) | ((v >>> 8) & 0xf00) | ((v >>> 12) & 0xf000)
          dst.set(i16, to + k * 32 + lane * 2, packed.toShort)
        }
      }
    }
    MemorySegment.copy(s, b, dst, to + 144, 4)

  private def six(s: MemorySegment, b: Long, dst: MemorySegment, to: Long): Unit =
    loop(16) { lane =>
      val g = lane / 2
      val side = lane & 1
      dst.set(byte, to + 192 + g + side * 8, s.get(byte, b + 192 + 2 * g + side))
      loop(2) { k =>
        val i = side * 16 + k * 8
        val lo = b + (g / 4) * 64 + (g & 1) * 32 + i
        val hi = b + 128 + (g / 4) * 32 + i
        inline def code(j: Int): Long =
          val low = ((s.get(byte, lo + j).toInt & 255) >>> ((g & 2) * 2)) & 15
          val high = ((s.get(byte, hi + j).toInt & 255) >>> ((g & 3) * 2)) & 3
          (low | (high << 4)).toLong
        val bits = code(0) | (code(1) << 6) | (code(2) << 12) | (code(3) << 18) |
          (code(4) << 24) | (code(5) << 30) | (code(6) << 36) | (code(7) << 42)
        loop(3)(j => dst.set(i16, to + (k * 3 + j) * 32 + lane * 2, (bits >>> (16 * j)).toShort))
      }
    }
    dst.set(i16, to + 208, s.get(i16, b + 208))
