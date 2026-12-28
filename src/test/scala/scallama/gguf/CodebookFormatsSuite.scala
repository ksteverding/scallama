package scallama.gguf

import java.lang.foreign.{Arena, MemorySegment}
import scallama.ExpertFixture

/** The codebook formats IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. */
class CodebookFormatsSuite extends munit.FunSuite:
  import CodebookFormatsSuite.*

  test("IQ3_XXS: four magnitudes from 256 points, sign bits and a 3-bit scale for each group of 32") {
    val block = new Array[Byte](98)
    half(0.5f).copyToArray(block)
    block(66) = 1    // the first sign index has its low bit set
    block(69) = 0x10 // the first group's scale is 1
    val read = Dequant.all(tensor(GgmlType.IQ3_XXS, 256, block))
    assertEquals(read.slice(0, 8).toSeq, Seq(-1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, -1.5f))
    block(2) = 2 // the third point
    val third = Dequant.all(tensor(GgmlType.IQ3_XXS, 256, block))
    assertEquals(third.slice(0, 8).toSeq, Seq(-13.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, 1.5f, -1.5f))
  }

  test("IQ2_XXS: eight magnitudes from 256 points and a 4-bit scale in the top nibble of each sign word") {
    val block = new Array[Byte](66)
    half(1f).copyToArray(block)
    block(2) = 1    // the first grid index is 1
    block(6) = 1    // the first sign index has its low bit set
    block(9) = 0x10 // the first group's scale is 1
    val read = Dequant.all(tensor(GgmlType.IQ2_XXS, 256, block))
    assertEquals(read.slice(0, 8).toSeq, Seq(-16.125f, 3f, 3f, 3f, 3f, 3f, 3f, -3f))
    val other = new Array[Byte](66)
    half(1f).copyToArray(other)
    other(2) = 2 // the third grid point
    other(6) = 1
    other(9) = 0x10
    assertEquals(Dequant.all(tensor(GgmlType.IQ2_XXS, 256, other)).slice(0, 8).toSeq,
      Seq(-9.375f, 9.375f, 3f, 3f, 3f, 3f, 3f, -3f))
  }

  test("IQ2_XS: two scales for the two halves of each group of 32, with 9-bit grid indices") {
    val block = new Array[Byte](74)
    half(1f).copyToArray(block)
    block(2) = 0x01
    block(3) = 0x02 // the first 9-bit grid index is 1 and its sign index is 1
    block(66) = 0x12 // the first group's two scales are 2 and 1
    val read = Dequant.all(tensor(GgmlType.IQ2_XS, 256, block))
    assertEquals(read.slice(0, 16).toSeq, Seq(-26.875f, 5f, 5f, 5f, 5f, 5f, 5f, -5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f))
    val other = new Array[Byte](74)
    half(1f).copyToArray(other)
    other(2) = 0x02
    other(3) = 0x02 // the third 9-bit grid index is 2 and its sign index is 1
    other(66) = 0x12
    assertEquals(Dequant.all(tensor(GgmlType.IQ2_XS, 256, other)).slice(0, 16).toSeq,
      Seq(-15.625f, 15.625f, 5f, 5f, 5f, 5f, 5f, -5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f))
  }

  test("IQ2_S: ten grid index bits, sign bytes and two scales for each group of 32") {
    val block = new Array[Byte](82)
    half(1f).copyToArray(block)
    block(2) = 1     // the first grid index is 1
    block(34) = 0x81.toByte // the first sign byte negates weights 0 and 7
    block(74) = 0x12 // the first group's two scales are 2 and 1
    val read = Dequant.all(tensor(GgmlType.IQ2_S, 256, block))
    assertEquals(read.slice(0, 16).toSeq, Seq(-26.875f, 5f, 5f, 5f, 5f, 5f, 5f, -5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f))
    val other = new Array[Byte](82)
    half(1f).copyToArray(other)
    other(2) = 2 // the third grid point
    other(34) = 0x81.toByte
    other(74) = 0x12
    assertEquals(Dequant.all(tensor(GgmlType.IQ2_S, 256, other)).slice(0, 16).toSeq,
      Seq(-15.625f, 15.625f, 5f, 5f, 5f, 5f, 5f, -5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f, 5f))
  }

  test("IQ2_S decodes grid points 512 and 1023 with the tenth bit set") {
    val block = new Array[Byte](82)
    half(8f).copyToArray(block) // the scale with zero nibbles is 8 × 0.5 / 4 = 1
    block(3) = 0xff.toByte
    block(66) = 0x0e // high pairs 10 and 11, low bytes 0 and 255
    val read = Dequant.all(tensor(GgmlType.IQ2_S, 256, block))
    // The little-endian bytes of points 512 and 1023 in IQ2S_GRID (iq.cuh).
    assertEquals(read.take(8).toSeq, Seq(25f, 25f, 43f, 8f, 25f, 8f, 8f, 25f))
    assertEquals(read.slice(8, 16).toSeq, Seq.fill(8)(43f))
  }

  test("IQ3_S: a point of four magnitudes, its ninth bit in qh and a sign byte for each eight weights") {
    // Point 0 is (1, 1, 1, 1), point 3 is (11, 1, 1, 1) and point 511 is (1, 1, 15, 15).
    val block = new Array[Byte](110)
    half(0.5f).copyToArray(block)
    block(2) = 3 // the first four weights of group 0
    block(2 + 8) = 0xff.toByte // those of group 1, with a ninth bit
    block(66 + 1) = 1
    block(74) = 0x05 // weights 0 and 2 of group 0 are negative
    block(106) = 0x20 // group 0 has the scale 1, group 1 the scale 5
    val read = Dequant.all(tensor(GgmlType.IQ3_S, 256, block))
    assertEquals(read.slice(0, 8).toSeq, Seq(-5.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f))
    assertEquals(read.slice(32, 40).toSeq, Seq(2.5f, 2.5f, 37.5f, 37.5f, 2.5f, 2.5f, 2.5f, 2.5f))
    val other = new Array[Byte](110)
    half(0.5f).copyToArray(other)
    other(2) = 4 // the fifth point
    other(2 + 8) = 0xff.toByte
    other(66 + 1) = 1
    other(74) = 0x05
    other(106) = 0x20
    assertEquals(Dequant.all(tensor(GgmlType.IQ3_S, 256, other)).slice(0, 8).toSeq,
      Seq(-7.5f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f))
  }

  test("IQ1_M: eight weights of -1, 0 or 1 moved by an eighth, and a scale for every sixteen weights") {
    val block = new Array[Byte](56)
    // The half 1, 0x3c00, in the top four bits of the four words of scales.
    block(48 + 2 * 2 + 1) = 0xc0.toByte
    block(48 + 2 * 3 + 1) = 0x30
    block(0) = 1        // the second point: its first weight is 1, the others are -1
    block(32) = 0x80.toByte // the second eight weights are moved down
    block(48) = 0x08    // the first sixteen weights have the scale 1, the next the scale 3
    val read = Dequant.all(tensor(GgmlType.IQ1_M, 256, block))
    assertEquals(read.slice(0, 8).toSeq, Seq(1.125f, -0.875f, -0.875f, -0.875f, -0.875f, -0.875f, -0.875f, -0.875f))
    assertEquals(read.slice(8, 16).toSeq, Seq.fill(8)(-1.125f))
    assertEquals(read.slice(16, 32).toSeq, Seq.fill(16)(3 * -0.875f))
    assertEquals(read.slice(32, 256).toSeq, Seq.fill(224)(-0.875f))
    val other = new Array[Byte](56)
    other(48 + 2 * 2 + 1) = 0xc0.toByte
    other(48 + 2 * 3 + 1) = 0x30
    other(0) = 2 // the third point
    other(32) = 0x80.toByte
    other(48) = 0x08
    assertEquals(Dequant.all(tensor(GgmlType.IQ1_M, 256, other)).slice(0, 8).toSeq,
      Seq(0.125f, 0.125f, -0.875f, -0.875f, -0.875f, -0.875f, -0.875f, -0.875f))
  }

  for tpe <- Seq(GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S) do
    test(s"random $tpe blocks decode as the reference transcription does") {
      val rng = scala.util.Random(tpe.id)
      val bytes = new Array[Byte](3 * tpe.blockBytes)
      rng.nextBytes(bytes)
      for b <- 0 until 3 do
        val scale = 0.25f + b * 0.125f
        if tpe == GgmlType.IQ1_M then ExpertFixture.scaleIq1m(MemorySegment.ofArray(bytes), 56L * b, scale)
        else half(scale).copyToArray(bytes, b * tpe.blockBytes)
      val got = Dequant.all(tensor(tpe, 3 * tpe.blockElems, bytes))
      val want = Reference.decode(tpe, bytes)
      assertEquals(got.length, want.length)
      for i <- got.indices do assertEquals(java.lang.Float.floatToRawIntBits(got(i)), java.lang.Float.floatToRawIntBits(want(i)), clues(i))
    }

object CodebookFormatsSuite:
  private[gguf] def half(v: Float): Array[Byte] =
    val h = java.lang.Float.floatToFloat16(v)
    Array(h.toByte, (h >> 8).toByte)

  private[gguf] def tensor(tpe: GgmlType, cols: Int, bytes: Array[Byte]): TensorInfo =
    TensorInfo("t", IArray(cols), tpe, Arena.global().allocate(bytes.length, 64).copyFrom(MemorySegment.ofArray(bytes)), None)

  /** A transcription of the reference decoders, one format at a time, over `Codebook`. */
  private object Reference:
    private def u8(bytes: Array[Byte], at: Int): Int = bytes(at) & 0xff
    private def u16(bytes: Array[Byte], at: Int): Int = u8(bytes, at) | (u8(bytes, at + 1) << 8)
    private def u32(bytes: Array[Byte], at: Int): Int = u16(bytes, at) | (u16(bytes, at + 2) << 16)
    private def signs(index: Int): Int = index | ((Integer.bitCount(index) & 1) << 7)
    private def sign(value: Float, bits: Int, j: Int): Float = value * (if ((bits >>> j) & 1) == 1 then -1f else 1f)
    private def byte(value: Long, j: Int): Int = ((value >>> (8 * j)) & 0xffL).toInt

    def decode(tpe: GgmlType, bytes: Array[Byte]): Array[Float] =
      val blocks = bytes.length / tpe.blockBytes
      val out = new Array[Float](blocks * tpe.blockElems)
      for block <- 0 until blocks do
        val base = block * tpe.blockBytes
        val o = block * tpe.blockElems
        val d = java.lang.Float.float16ToFloat(u16(bytes, base).toShort)
        tpe match
          case GgmlType.IQ1_M =>
            val sc = Array.tabulate(4)(i => u16(bytes, base + 48 + 2 * i))
            val whole = java.lang.Float.float16ToFloat(((sc(0) >> 12) | ((sc(1) >> 8) & 0xf0) | ((sc(2) >> 4) & 0xf00) | (sc(3) & 0xf000)).toShort)
            for ib <- 0 until 8 do
              val dl = Array(0, 3).map(i => whole * (2 * ((sc(ib / 2) >> (6 * (ib % 2) + i)) & 7) + 1))
              for l <- 0 until 4 do
                val qh = u8(bytes, base + 32 + 2 * ib + l / 2)
                val grid = Codebook.IQ1_M(u8(bytes, base + 4 * ib + l) | ((qh << (if l % 2 == 0 then 8 else 4)) & 0x700))
                val delta = if (qh & (if l % 2 == 0 then 0x08 else 0x80)) != 0 then -0.125f else 0.125f
                for j <- 0 until 8 do out(o + 32 * ib + 8 * l + j) = dl(l / 2) * (((grid >>> (2 * j)) & 3) - 1 + delta)
          case GgmlType.IQ2_XXS =>
            for ib <- 0 until 8 do
              val at = base + 2 + 8 * ib
              val aux0 = u32(bytes, at)
              val aux1 = u32(bytes, at + 4)
              val db = d * (0.5f + (aux1 >>> 28).toFloat) * 0.25f
              for l <- 0 until 4 do
                val grid = Codebook.IQ2_XXS((aux0 >>> (8 * l)) & 0xff)
                val sg = signs((aux1 >>> (7 * l)) & 127)
                for j <- 0 until 8 do out(o + 32 * ib + 8 * l + j) = sign(db * byte(grid, j).toFloat, sg, j)
          case GgmlType.IQ2_XS =>
            for ib <- 0 until 8 do
              val sc = u8(bytes, base + 66 + ib)
              val db = Array(d * (0.5f + (sc & 0xf)) * 0.25f, d * (0.5f + (sc >>> 4)) * 0.25f)
              for l <- 0 until 4 do
                val q = u16(bytes, base + 2 + 2 * (4 * ib + l))
                val grid = Codebook.IQ2_XS(q & 511)
                val sg = signs(q >>> 9)
                for j <- 0 until 8 do out(o + 32 * ib + 8 * l + j) = sign(db(l / 2) * byte(grid, j).toFloat, sg, j)
          case GgmlType.IQ2_S =>
            for ib <- 0 until 8 do
              val sc = u8(bytes, base + 74 + ib)
              val db = Array(d * (0.5f + (sc & 0xf)) * 0.25f, d * (0.5f + (sc >>> 4)) * 0.25f)
              val qh = u8(bytes, base + 66 + ib)
              for l <- 0 until 4 do
                val q = u8(bytes, base + 2 + 4 * ib + l) | ((qh << (8 - 2 * l)) & 0x300)
                val grid = Codebook.IQ2_S(q)
                val sg = u8(bytes, base + 34 + 4 * ib + l)
                for j <- 0 until 8 do out(o + 32 * ib + 8 * l + j) = sign(db(l / 2) * byte(grid, j).toFloat, sg, j)
          case GgmlType.IQ3_XXS =>
            for ib <- 0 until 8 do
              val qs = base + 2 + 8 * ib
              val aux = u32(bytes, base + 66 + 4 * ib)
              val db = d * (0.5f + (aux >>> 28).toFloat) * 0.5f
              for l <- 0 until 4 do
                val sg = signs((aux >>> (7 * l)) & 127)
                val g1 = Codebook.IQ3_XXS(u8(bytes, qs + 2 * l))
                val g2 = Codebook.IQ3_XXS(u8(bytes, qs + 2 * l + 1))
                for j <- 0 until 4 do
                  out(o + 32 * ib + 8 * l + j) = sign(db * ((g1 >>> (8 * j)) & 0xff).toFloat, sg, j)
                  out(o + 32 * ib + 8 * l + 4 + j) = sign(db * ((g2 >>> (8 * j)) & 0xff).toFloat, sg, j + 4)
          case GgmlType.IQ3_S =>
            for p <- 0 until 4 do
              val sc = u8(bytes, base + 106 + p)
              val db1 = d * (1 + 2 * (sc & 0xf)).toFloat
              val db2 = d * (1 + 2 * (sc >>> 4)).toFloat
              for part <- 0 until 2 do
                val db = if part == 0 then db1 else db2
                val qs = base + 2 + 16 * p + 8 * part
                val qh = u8(bytes, base + 66 + 2 * p + part)
                val sg = base + 74 + 8 * p + 4 * part
                for l <- 0 until 4 do
                  val g1 = Codebook.IQ3_S(u8(bytes, qs + 2 * l) | ((qh << (8 - 2 * l)) & 256))
                  val g2 = Codebook.IQ3_S(u8(bytes, qs + 2 * l + 1) | ((qh << (7 - 2 * l)) & 256))
                  val s = u8(bytes, sg + l)
                  for j <- 0 until 4 do
                    out(o + 64 * p + 32 * part + 8 * l + j) = sign(db * (2 * ((g1 >>> (3 * j)) & 7) + 1).toFloat, s, j)
                    out(o + 64 * p + 32 * part + 8 * l + 4 + j) = sign(db * (2 * ((g2 >>> (3 * j)) & 7) + 1).toFloat, s, j + 4)
          case other => throw IllegalArgumentException(s"$other")
      out
