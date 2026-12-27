package scallama.gguf

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scala.util.Using

class BonsaiFormatSuite extends munit.FunSuite:
  private val weight = "blk.0.ffn_up.weight"

  // A GGUF with one row of 128 weights. Its type number need not be one the engine reads.
  private def withRow(id: Int)(check: Path => Unit): Unit =
    val name = weight.getBytes(UTF_8)
    val file = ByteBuffer.allocate(96 + 64).order(ByteOrder.LITTLE_ENDIAN) // header and row padded to 32 bytes
    file.putInt(0x46554747).putInt(3).putLong(1).putLong(0)
    file.putLong(name.length).put(name).putInt(2).putLong(128).putLong(1).putInt(id).putLong(0)
    val path = Files.createTempFile("scallama-bonsai", ".gguf")
    try
      Files.write(path, file.array())
      check(path)
    finally Files.delete(path)

  for (id, format) <- Seq(142 -> "PQ2_0", 143 -> "PTQ1_0") do
    test(s"a $format tensor is refused by name and the error points to Q2_0"):
      withRow(id) { path =>
        val message = intercept[GgufError](GgufFile.open(path).close()).message
        assert(message.contains(weight), message)
        val words = message.split("\\W+")
        assert(words.contains(format), message)
        assert(words.contains("Q2_0"), message)
      }

  test("type 42 still reads as two Q2_0 blocks per 128 weights"):
    withRow(42) { path =>
      Using.resource(GgufFile.open(path)) { file =>
        val row = file.tensor(weight)
        assertEquals(row.tpe, GgmlType.Q2_0)
        assertEquals(row.data.byteSize(), 36L)
      }
    }
