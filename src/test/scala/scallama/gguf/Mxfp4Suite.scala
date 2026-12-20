package scallama.gguf

import java.lang.foreign.MemorySegment
import java.nio.{ByteBuffer, ByteOrder}
import java.security.MessageDigest
import java.util.HexFormat

class Mxfp4Suite extends scallama.GptOssFixture:
  test("E8M0 scale followed by independent low and high E2M1 half-blocks") {
    val bytes = Array.tabulate[Byte](16)(i => ((15 - i) << 4 | i).toByte)
    def block(scale: Int) = TensorInfo("mx", IArray(32), GgmlType.MXFP4, MemorySegment.ofArray(scale.toByte +: bytes))
    val levels = Seq(0f, 1f, 2f, 3f, 4f, 6f, 8f, 12f, -0f, -1f, -2f, -3f, -4f, -6f, -8f, -12f)
    assertEquals(Dequant.all(block(128)).toSeq, levels ++ levels.reverse)
    assertEquals(java.lang.Float.floatToRawIntBits(Dequant.all(block(128))(8)), 0x80000000)
    assertEquals(Dequant.all(block(0))(2), Math.scalb(1f, -127))
    assertEquals(Dequant.all(block(254))(7), Float.PositiveInfinity)
    assert(Dequant.all(block(255)).forall(_.isNaN))
  }

  test("the first 2880 gate weights have the independent E2M1 row digest") {
    with20b { file =>
      val gate = file.tensor("blk.0.ffn_gate_exps.weight")
      assertEquals(gate.tpe, GgmlType.MXFP4)
      val row = new Array[Float](gate.cols)
      Dequant.row(gate, 0, row)
      val bytes = ByteBuffer.allocate(row.length * 4).order(ByteOrder.LITTLE_ENDIAN)
      row.foreach(bytes.putFloat)
      // tools/measure/mxfp4.py GGUF 208662496 90, on the pinned Ollama blob.
      assertEquals(HexFormat.of.formatHex(MessageDigest.getInstance("SHA-256").digest(bytes.array())),
        "ee9075f28452f3ee1b128df9366f422f9df0984d1d125f3ef5295e756f3bb75c")
    }
  }
