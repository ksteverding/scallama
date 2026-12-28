package scallama.gguf

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import java.nio.file.{Files, Path}
import scala.util.Using

class FileTableSuite extends munit.FunSuite:
  private val file = FunFixture[Path](_ => Files.createTempFile("scallama-table", ".gguf"), path => Files.delete(path))

  file.test("opening a file and reading its summary name the tensor listed twice") { path =>
    val weight = Tensor("output.weight", Seq(8))
    Files.write(path, MadeUpGguf.bytes(Nil, Seq(weight, Tensor("bias", Seq(1)), weight)))
    val message = intercept[GgufError](GgufFile.open(path).close()).message
    assert(message.contains(path.toString), message)
    assert(message.contains(weight.name), message)
    assert(message.contains("duplicate") || message.contains("twice"), message)
    assertEquals(intercept[GgufError](GgufFile.summary(path)).message, message)
  }

  file.test("a repeated metadata key has only its last value in the summary too") { path =>
    val list = Meta.Ints(Seq(1, 2))
    val metadata = Seq("layers" -> list, "widths" -> Meta.Num(1), "layers" -> Meta.Num(2), "widths" -> list)
    Files.write(path, MadeUpGguf.bytes(metadata, Nil))
    Using.resource(GgufFile.open(path)) { opened =>
      assertEquals(opened.metadata.keys.toList, List("layers", "widths"))
      assertEquals(opened[Int]("layers"), 2)
      assertEquals(opened[IArray[Int]]("widths").toSeq, list.values)
      val message = intercept[GgufError](opened[Int]("widths")).message
      assert(message.contains("widths"), message)
    }
    val summary = GgufFile.summary(path)
    assertEquals(summary.values, Map("layers" -> MetaValue.Num(2)))
    assertEquals(summary.lists, Map("widths" -> 2L))
  }

  file.test("a file short by one byte names the tensor it cuts off") { path =>
    val bytes = MadeUpGguf.bytes(Nil, Seq(Tensor("bias", Seq(1)), Tensor("output.weight", Seq(8))))
    Files.write(path, bytes)
    Using.resource(GgufFile.open(path))(opened => assertEquals(opened.tensor("output.weight").data.byteSize(), 32L))
    Files.write(path, bytes.dropRight(1))
    val message = intercept[GgufError](GgufFile.open(path).close()).message
    assert(message.contains(path.toString), message)
    assert(message.contains("output.weight"), message)
    assert(message.contains(s"${bytes.length - 1} bytes"), message)
  }

  file.test("an unaligned tensor names its offset and the alignment the file declares") { path =>
    // The data starts at byte 128. The fixture places the second tensor 32 bytes after the first.
    val tensors = Seq(Tensor("x", Seq(1)), Tensor("bias", Seq(1)))
    Files.write(path, MadeUpGguf.bytes(Seq("general.alignment" -> Meta.Num(64)), tensors))
    val message = intercept[GgufError](GgufFile.open(path).close()).message
    assert(message.contains(path.toString), message)
    assert(message.contains("bias"), message)
    assert(message.contains("offset 32"), message)
    assert(message.contains("aligned to 64"), message)
  }
