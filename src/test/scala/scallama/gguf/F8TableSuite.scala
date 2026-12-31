package scallama.gguf

import java.nio.file.Files
import scala.util.Using
import scallama.{MadeUpGguf, MadeUpStore}
import scallama.MadeUpGguf.{Tensor, bytes, splitNumbers}

class F8TableSuite extends MadeUpStore:
  private val table = "per_layer_token_embd.weight"
  private val scale = "per_layer_token_embd.scale"
  private def kind = GgmlType.F8_E4M3
  private def values = Tensor(table, Seq(2, 128), kind, raw = (0 until 256).map(_.toByte))
  private val factor = Tensor(scale, Seq(1), f32 = Seq(0.25f))

  test("type 43 is signed E4M3 with one multiplier for both rows") {
    MadeUpGguf.withFile(Nil, Seq(values, factor)) { file =>
      val t = file.tensor(table)
      assertEquals(t.data.byteSize(), 256L)
      assertEquals(t.factors.map(_.toList), Option(List(0.25f)))
      assert(!file.tensors.contains(scale) && file.storedTensors.contains(scale))
      val result = Dequant.all(t)
      // The first two exponent codes have equal spacing. The next fourteen
      // double the spacing at each power of two. Both signs end in a NaN.
      for b <- 0 until 256 do
        val magnitude = b % 128
        if magnitude == 127 then assert(result(b).isNaN)
        else
          val step = Math.scalb(1.0, (magnitude / 8).max(1) - 10)
          val n = if magnitude < 8 then magnitude else 8 + magnitude % 8
          val expected = (step * n * (if b < 128 then 0.25 else -0.25)).toFloat
          assertEquals(java.lang.Float.floatToRawIntBits(result(b)), java.lang.Float.floatToRawIntBits(expected), clues(b))
      assertEquals(result.take(2).toSeq, Seq(0f, 1f / 2048))
      assertEquals(result(56), 0.25f)
      assertEquals(result(254), -112f)
    }
  }

  test("a missing, misplaced or malformed scale cannot silently give an unscaled table") {
    for other <- Seq(Nil, Seq(factor.copy(name = "elsewhere.scale")), Seq(factor.copy(dims = Seq(2), f32 = Seq(1f, 2f))),
        Seq(Tensor(scale, Seq(1), GgmlType.F16)), Seq(factor.copy(f32 = Seq(Float.NaN)))) do
      val error = intercept[GgufError](MadeUpGguf.withFile(Nil, values +: other)(_.tensors.size))
      assert(error.getMessage.contains(scale), error.getMessage)
  }

  test("a type 43 tensor outside the two-dimensional table is refused") {
    for wrong <- Seq(values.copy(name = "output.weight"), values.copy(dims = Seq(256))) do
      val error = intercept[GgufError](MadeUpGguf.withFile(Nil, Seq(wrong, factor))(_.tensors.size))
      assert(error.getMessage.contains(wrong.name) && error.getMessage.contains("F8_E4M3"), error.getMessage)
  }

  store.test("a later part finds the table scale in a different part") { dir =>
    val first = Files.write(dir.resolve("table-00001-of-00002.gguf"), bytes(splitNumbers(0, 2, 2), Seq(factor)))
    val second = Files.write(dir.resolve("table-00002-of-00002.gguf"), bytes(splitNumbers(1, 2, 2), Seq(values)))
    for path <- Seq(first, second) do
      Using.resource(GgufFile.openForTensor(path)) { file =>
        assertEquals(file.files, Seq(first, second))
        val out = Array.fill(130)(42f)
        Dequant.reader(file.tensor(table))(1, out, 1)
        assertEquals(out(0), 42f)
        assertEquals(out(57), -0.25f)
        assertEquals(out(129), 42f)
      }
    Files.delete(first)
    assert(intercept[GgufError](GgufFile.openForTensor(second).close()).message.contains(first.toString))
  }

  store.test("a later part with the table in NVFP4 asks the other parts for the scale it may have there") { dir =>
    val nvfp4 = Tensor(table, Seq(2, 64), GgmlType.NVFP4)
    for (others, expected) <- Seq(Seq(factor) -> Some(List(0.25f)), Seq(factor.copy(name = "elsewhere")) -> None) do
      Files.write(dir.resolve("table-00001-of-00002.gguf"), bytes(splitNumbers(0, 2, 2), others))
      val second = Files.write(dir.resolve("table-00002-of-00002.gguf"), bytes(splitNumbers(1, 2, 2), Seq(nvfp4)))
      Using.resource(GgufFile.openForTensor(second))(file => assertEquals(file.tensor(table).factors.map(_.toList), expected))
  }

  store.test("looking up a scale cannot replace part three of two with a different table") { dir =>
    val first = Files.write(dir.resolve("table-00001-of-00002.gguf"), bytes(splitNumbers(0, 2, 2), Seq(factor)))
    val second = Files.write(dir.resolve("table-00002-of-00002.gguf"), bytes(splitNumbers(1, 2, 2), Seq(values)))
    val third = Files.write(dir.resolve("table-00003-of-00002.gguf"), bytes(splitNumbers(2, 2, 2), Seq(values)))
    Using.resource(GgufFile.openForTensor(second))(file => assertEquals(file.files, Seq(first, second)))
    assert(intercept[GgufError](GgufFile.openForTensor(third).close()).message.contains(third.toString))
  }

  store.test("a detached part with its own table scale still opens alone") { dir =>
    val second = Files.write(dir.resolve("table.gguf"), bytes(splitNumbers(1, 2, 3), Seq(values, factor)))
    Using.resource(GgufFile.openForTensor(second)) { file =>
      assertEquals(file.files, Seq(second))
      assertEquals(Dequant.all(file.tensor(table))(56), 0.25f)
    }
  }
