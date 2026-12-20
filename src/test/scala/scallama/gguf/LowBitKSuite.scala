package scallama.gguf

import java.lang.foreign.MemorySegment
import java.nio.{ByteBuffer, ByteOrder}
import java.security.MessageDigest
import java.util.HexFormat

class LowBitKSuite extends munit.FunSuite:
  // Digests of the 768 little-endian floats returned by ggml dequantize_row_q{2,3,5}_K
  // in Ollama 0.40.22 for these three blocks. The odd blocks also exercise Q3_K at 2 mod 4.
  private val fixtures = Seq(
    (10, 84, "61e45d5eb48c6ce3a8c9084dcf11810de67739a70f711f85cace203ca866b81d"),
    (11, 110, "c716424a00a0e42093232ff39eac9799f63319e28c296b108596f2109336eaeb"),
    (13, 176, "e47f954e18a371a32f77b2e8f73604f7327a9800a5fd544aa21fc3f91c78c641"),
  )

  for (id, size, digest) <- fixtures do
    test(s"ggml type $id decodes every weight in three K blocks") {
      val tpe = GgmlType.fromId(id).fold(fail(_), identity)
      assertEquals((tpe.blockElems, tpe.blockBytes), (256, size))
      val bytes = Array.tabulate[Byte](3 * size) { i =>
        (23 + i * 73 + i * i * 17 + i * i * i * 11 + i / 11 * 69).toByte
      }
      val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
      def scale(at: Int, x: Float): Unit = buffer.putShort(at, java.lang.Float.floatToFloat16(x)): Unit
      for j <- 0 until 3 do
        if id == 11 then scale(j * size + 108, (j - 1.5f) / 128)
        else
          val at = j * size + (if id == 10 then 80 else 0)
          scale(at, (j + 1f) / 64)
          scale(at + 2, (j + 2f) / 128)
      val tensor = TensorInfo("weights", IArray(3, 256), tpe, MemorySegment.ofArray(bytes))
      val decoded = Dequant.all(tensor)
      val out = ByteBuffer.allocate(4 * decoded.length).order(ByteOrder.LITTLE_ENDIAN)
      out.asFloatBuffer().put(decoded)
      assertEquals(HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(out.array())), digest)
      val tail = Array.fill(514)(42f)
      Dequant.range(tensor, 256, 512, tail, 1)
      assertEquals(tail.toSeq, 42f +: decoded.drop(256).toSeq :+ 42f)
    }
