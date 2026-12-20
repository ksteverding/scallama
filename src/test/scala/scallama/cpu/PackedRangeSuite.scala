package scallama.cpu

import java.lang.foreign.{Arena, MemorySegment}
import java.lang.Float.{floatToFloat16, floatToRawIntBits}
import java.nio.{ByteBuffer, ByteOrder}
import scala.util.Using
import scallama.gguf.{Dequant, GgmlType, TensorInfo}

class PackedRangeSuite extends munit.FunSuite:
  private val count = 3 * 256

  // Start one byte into a segment. Skip the first block and decode to
  // the last byte of the last one. Compare even the signs of zeros.
  private def check(format: GgmlType)(encode: (ByteBuffer, Int, Int) => Float): Unit =
    val bytes = Array.fill(1 + 3 * format.blockBytes)(0.toByte)
    val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    val expected = Array.tabulate(count)(i => encode(b, 1 + i / 256 * format.blockBytes, i))
    Using.resource(Arena.ofConfined()) { arena =>
      val heap = MemorySegment.ofArray(bytes)
      val native = arena.allocate(bytes.length, 16)
      native.copyFrom(heap)
      for data <- Seq(heap, native) do
        val t = TensorInfo("w", IArray(3, 256), format, data.asSlice(1))
        val out = Array.fill(514)(12345f)
        Dequant.range(t, 256L, 512, out, 1)
        val values = 12345f +: expected.drop(256).toSeq :+ 12345f
        assertEquals(out.toSeq.map(floatToRawIntBits), values.map(floatToRawIntBits), clues(data.isNative))

        // A selected expert uses the vector reader for the same row.
        // Probe every coordinate separately so errors cannot cancel.
        val row = ExpertRows(256, vectorized = true)
        val basis = new Array[Float](256)
        for r <- 1 to 2 do
          row.read(t, r, 256)
          for col <- basis.indices do
            basis(col) = 1f
            val value = row.dot(basis, 0, 256)
            assertEquals(value, expected(r * 256 + col) + 0f, clues(format, r, col))
            basis(col) = 0f
    }

  for (format, bits) <- Seq(GgmlType.Q4_K -> 4, GgmlType.Q5_K -> 5) do
    test(s"$format reads all six bits of the scale and minimum in each block") {
      check(format) { (b, pos, i) =>
        val block = i / 256
        val d = (block - 1.5f) / 2
        val dmin = (block + 1f) / 8
        b.putShort(pos, floatToFloat16(d)).putShort(pos + 2, floatToFloat16(dmin))
        val group = i / 32 % 8
        def scale(g: Int) = (g * 29 + 9 * block) % 64
        def minimum(g: Int) = (g * 11 + 48 + 17 * block) % 64
        val j = group % 4
        b.put(pos + 4 + j, (scale(j) | (scale(j + 4) >> 4) << 6).toByte)
        b.put(pos + 8 + j, (minimum(j) | (minimum(j + 4) >> 4) << 6).toByte)
        b.put(pos + 12 + j, ((scale(j + 4) & 15) | (minimum(j + 4) << 4)).toByte)
        val at = pos + format.blockBytes - 128 + group / 2 * 32 + i % 32
        val q = (i * 7 + group + block) % (1 << bits)
        b.put(at, (b.get(at) | ((q & 15) << (4 * (group % 2)))).toByte)
        if bits == 5 then
          val high = pos + 16 + i % 32
          val _ = b.put(high, (b.get(high) | ((q >> 4) << group)).toByte)
        d * scale(group) * q - dmin * minimum(group)
      }
    }

  test("Q6_K reads all four high-bit pairs and changes signed scales every 16 columns") {
    check(GgmlType.Q6_K) { (b, pos, i) =>
      val d = if i < 512 then 0.25f else -0.125f
      val scale = (i / 16 * 49 - 128).toByte
      b.putShort(pos + 208, floatToFloat16(d))
      b.put(pos + 192 + i / 16 % 16, scale)
      val q = (i * 17 + i / 32 * 7) & 63
      val half = i / 128 % 2
      val group = i / 32 % 4
      val low = pos + half * 64 + i % 64
      val high = pos + 128 + half * 32 + i % 32
      b.put(low, (b.get(low) | ((q & 15) << (group / 2 * 4))).toByte)
      b.put(high, (b.get(high) | ((q >> 4) << (group * 2))).toByte)
      d * scale * (q - 32)
    }
  }
