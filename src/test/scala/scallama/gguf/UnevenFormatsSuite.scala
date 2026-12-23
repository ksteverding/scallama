package scallama.gguf

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.{ByteBuffer, ByteOrder}
import java.util.HexFormat
import java.util.zip.CRC32
import scala.collection.immutable.VectorMap
import scala.util.Using

/** IQ4_NL, IQ4_XS, IQ3_S and NVFP4, which files named Q4_K_M hold too. */
class UnevenFormatsSuite extends munit.FunSuite:
  import UnevenFormatsSuite.*

  for (tpe, block, expected) <- Real do
    test(s"a $tpe block of a published file reads as gguf-py's numpy code reads it") {
      val bytes = HexFormat.of().parseHex(block)
      assertEquals(bytes.length, tpe.blockBytes)
      assertEquals(crc(Dequant.all(tensor(tpe, tpe.blockElems, bytes))), expected)
    }

  test("IQ4_NL: a scale times one of sixteen uneven levels, the low four bits first") {
    val fours = Array.tabulate[Byte](16)(j => (j | ((15 - j) << 4)).toByte)
    val read  = Dequant.all(tensor(GgmlType.IQ4_NL, 32, half(0.5f) ++ fours))
    assertEquals(read.toSeq, (0 until 32).map(i => 0.5f * Uneven(if i < 16 then i else 31 - i)))
  }

  test("IQ4_XS: eight groups of 32 with a scale of -32 to 31 each, its high bits apart from its low") {
    val scales = Seq(-32, -17, -16, -1, 0, 1, 15, 31).map(_ + 32)
    val high   = scales.zipWithIndex.map((s, g) => (s >> 4) << (2 * g)).sum
    val low    = scales.grouped(2).map(pair => ((pair(0) & 15) | ((pair(1) & 15) << 4)).toByte).toArray
    val fours  = Array.tabulate[Byte](128)(j => (j % 16 | ((j / 16 + j) % 16 << 4)).toByte)
    val read   = Dequant.all(tensor(GgmlType.IQ4_XS, 256, half(0.25f) ++ Array(high.toByte, (high >> 8).toByte) ++ low ++ fours))
    val levels = (0 until 256).map(i => if i % 32 < 16 then Uneven(i % 16) else Uneven((i / 32 + i) % 16))
    assertEquals(read.map(_ + 0f).toSeq, (0 until 256).map(i => 0.25f * (scales(i / 32) - 32) * levels(i) + 0f))
  }

  test("IQ3_S: 512 points of four odd magnitudes, a sign for each weight and an odd scale for each group") {
    // Point 0 is (1, 1, 1, 1), point 3 is (11, 1, 1, 1) and point 511 is (1, 1, 15, 15).
    val block = new Array[Byte](110)
    half(0.5f).copyToArray(block)
    block(2) = 3                         // the first four weights of group 0
    block(2 + 8) = 0xff.toByte           // those of group 1, with a ninth bit
    block(66 + 1) = 1
    block(74) = 0x05                     // weights 0 and 2 of group 0 are negative
    block(106) = 0x20                    // group 0 has the scale 1, group 1 the scale 5
    val read = Dequant.all(tensor(GgmlType.IQ3_S, 256, block))
    assertEquals(read.slice(0, 8).toSeq, Seq(-5.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f))
    assertEquals(read.slice(32, 40).toSeq, Seq(2.5f, 2.5f, 37.5f, 37.5f, 2.5f, 2.5f, 2.5f, 2.5f))
  }

  test("NVFP4: a scale of four exponent and three fraction bits for every sixteen weights") {
    // 0x38 is 1, 0x3c is 1.5, 0x01 the smallest (2^-9), 0x7e the largest (448).
    val scales = Array[Byte](0x38, 0x3c, 0x01, 0x7e)
    val fours  = Array.tabulate[Byte](32)(j => (j % 8 | ((j % 8 + 8) << 4)).toByte)
    val levels = Seq(0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f)
    val read   = Dequant.all(tensor(GgmlType.NVFP4, 64, scales ++ fours))
    val values = Seq(1f, 1.5f, 1f / 512, 448f).flatMap(scale => (levels ++ levels.map(-_)).map(_ * scale))
    assertEquals(read.map(_ + 0f).toSeq, values.map(_ + 0f))
    assertEquals(Dequant.all(tensor(GgmlType.NVFP4, 64, Array[Byte](0, 0x7f, 0, 0x7f) ++ fours)).toSet, Set(0f))
  }

  test("an NVFP4 matrix is multiplied by the factor beside it, and each expert by its own") {
    val rng = scala.util.Random(3)
    val blocks = new Array[Byte](2 * 3 * 36)
    rng.nextBytes(blocks)
    val experts = tensor(GgmlType.NVFP4, 64, blocks).copy(name = "e.weight", shape = IArray(2, 3, 64))
    val factors = floats("e.scale", 0.5f, 3f)
    val matrix  = experts.copy(name = "m.weight", shape = IArray(6, 64))
    val other   = tensor(GgmlType.Q8_0, 32, new Array[Byte](34)).copy(name = "q.weight")
    val file    = VectorMap.from(Seq(experts, factors, matrix, floats("m.scale", 0.25f), other, floats("q.scale", 2f)).map(t => t.name -> t))
    val joined  = Factors.joined(file)
    assertEquals(joined.keys.toSeq, Seq("e.weight", "m.weight", "q.weight", "q.scale"))
    val plain = Dequant.all(experts)
    assertEquals(Dequant.all(joined("e.weight")).toSeq, plain.toSeq.zipWithIndex.map((v, i) => v * (if i < 3 * 64 then 0.5f else 3f)))
    assertEquals(Dequant.all(joined("m.weight")).toSeq, plain.toSeq.map(_ * 0.25f))
    val row = new Array[Float](64)
    Dequant.row(joined("e.weight"), 4, row)
    assertEquals(row.toSeq, plain.toSeq.slice(4 * 64, 5 * 64).map(_ * 3f), "a row of the second expert")
    assertEquals(Dequant.all(FusedRows.rows(joined("m.weight"), "part", 2, 1)).toSeq, plain.toSeq.slice(2 * 64, 3 * 64).map(_ * 0.25f))
    // What makes a tensor anew cannot leave them out.
    assertEquals(joined("m.weight").asRow.factor(0), 0.25f)
    assert(intercept[IllegalArgumentException](TensorInfo("m.weight", matrix.shape, matrix.tpe, matrix.data)).getMessage.contains("factors"))
    val message = intercept[GgufError](Factors.joined(file.updated("e.scale", floats("e.scale", 1f, 2f, 3f)))).message
    assert(message.contains("e.scale"), message)
  }

  test("IQ4_NL is written as Q8_0 without loss, IQ4_XS and IQ3_S with each scale rounded once") {
    Using.resource(Arena.ofConfined()) { scope =>
      for (tpe, block, _) <- Real if tpe != GgmlType.NVFP4 do
        val stored  = tensor(tpe, tpe.blockElems, HexFormat.of().parseHex(block))
        val recoded = Recode(stored, Set(GgmlType.F32, GgmlType.Q8_0), scope)
        assertEquals(recoded.tpe, GgmlType.Q8_0, tpe)
        val most = if tpe == GgmlType.IQ4_NL then 0f else 1f / 2048
        for (v, w) <- Dequant.all(recoded).zip(Dequant.all(stored)) do assert(Math.abs(v - w) <= most * Math.abs(w), s"$tpe: $v for $w")
    }
  }

  test("a grouped scale that float16 cannot hold is written as zeros") {
    Using.resource(Arena.ofConfined()) { scope =>
      val block = new Array[Byte](GgmlType.IQ4_XS.blockBytes)
      half(65504f).copyToArray(block)
      block(2) = 0xaa.toByte
      block(3) = 0xaa.toByte
      java.util.Arrays.fill(block, 4, 8, 0x22.toByte)
      val recoded = Recode(tensor(GgmlType.IQ4_XS, 256, block), Set(GgmlType.F32, GgmlType.Q8_0), scope)
      assertEquals(recoded.tpe, GgmlType.Q8_0)
      assertEquals(recoded.data.toArray(ValueLayout.JAVA_BYTE).toSeq, Seq.fill(GgmlType.Q8_0.byteSize(256L).toInt)(0.toByte))
    }
  }

object UnevenFormatsSuite:
  private val Uneven = Seq(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

  /** Block 5 of the first matrix of its format in Qwen3-0.6B-IQ4_NL and -IQ4_XS (Unsloth),
    * Qwen3-0.6B-IQ3_M (Bartowski) and Qwen3.5-0.8B-NVFP4-MTP, and the CRC-32 of the 32-bit floats
    * that `gguf.quants.dequantize` of gguf-py makes of it.
    */
  private val Real = Seq(
    (GgmlType.IQ4_NL, "bc8fb988c0c9567527d547664b49a5d9bca8", 4292539771L),
    (GgmlType.IQ4_XS, "4f01300ca509376b6bb84dd56096a55699b79278894c7d32541bc1d66b5e7ae4f5a192d320618599b49a9e5d557a74454c3809879b656dec" +
      "8740bbb8b2dd56876c49a645bc94be89db46888883ada3c352438e188e077bd86ac44e61f26ce0bc62763735586c54be939bc8f4655c4b4a748ab8847ba85a0c3" +
      "a79c8f840d2aaeab6075c43c5795557", 1401768980L),
    (GgmlType.IQ3_S, "260a212ed13ddd29a967a92d1fc7217aa4e23ce9402ec22d07d768ce73a9f389bab0368712a20aa92dbfe87dd8e1dc7ef412143fea498ee974" +
      "a5807ad29dd73380f789e29d1c65674b1c34341cbe5f27b2b40c2549ad5ffed149d6e30ea20cdde028250252df2df59bdb9f8dbcac", 3377969923L),
    (GgmlType.NVFP4, "6b746e6fb09af9f616da2c36044392b7305055e125e0c6144549060c1ea30ce6600aa060", 4279740168L),
  )

  private def half(v: Float): Array[Byte] =
    val h = java.lang.Float.floatToFloat16(v)
    Array(h.toByte, (h >> 8).toByte)

  private def tensor(tpe: GgmlType, cols: Int, bytes: Array[Byte]): TensorInfo =
    TensorInfo("t", IArray(cols), tpe, Arena.global().allocate(bytes.length, 64).copyFrom(MemorySegment.ofArray(bytes)), None)

  private def floats(name: String, values: Float*): TensorInfo =
    TensorInfo(name, IArray(values.length), GgmlType.F32, Arena.global().allocateFrom(ValueLayout.JAVA_FLOAT, values*))

  /** Of the values as little-endian 32-bit floats, a negative zero as zero. */
  private def crc(values: Array[Float]): Long =
    val bytes = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN)
    values.foreach(v => bytes.putFloat(v + 0f))
    val sum = CRC32()
    sum.update(bytes.array)
    sum.getValue
