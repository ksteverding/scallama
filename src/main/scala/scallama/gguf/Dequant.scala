// The block layouts and decoding rules are those defined by ggml (MIT License); see NOTICE.
package scallama.gguf

import scallama.loop
import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder

/** Host-side decoding of ggml tensor formats to 32-bit floats.
  *
  * This is the reference implementation of the quantization formats. The CUDA kernels in
  * `resources/kernels` implement the same layouts and are tested against this implementation.
  */
object Dequant:
  private val I8  = ValueLayout.JAVA_BYTE
  private val I16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  private val I32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  private val I64 = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  private val F32 = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)

  // Reads at a byte offset in the mapped file.
  extension (s: MemorySegment)
    private inline def u8(at: Long): Int     = s.get(I8, at) & 0xff
    private inline def s8(at: Long): Int     = s.get(I8, at).toInt
    private[scallama] inline def half(at: Long): Float = java.lang.Float.float16ToFloat(s.get(I16, at))

  /** Decodes row `row` of a matrix (or the whole of a vector when `row` is 0). */
  def row(t: TensorInfo, row: Int, out: Array[Float], outOff: Int = 0): Unit =
    range(t, row.toLong * t.cols, t.cols, out, outOff)

  trait RowReader:
    def apply(row: Int, out: Array[Float], offset: Int): Unit

  /** A mapped table that one worker reads repeatedly. The conversion is chosen once, and the
    * scratch space is kept for quantized formats that unpack their levels before multiplying.
    */
  def reader(t: TensorInfo): RowReader =
    val width = t.cols
    val data = t.data
    t.tpe match
      case GgmlType.F32 => (row, out, offset) => MemorySegment.copy(data, F32, row.toLong * width * 4, out, offset, width)
      case GgmlType.F16 => (row, out, offset) =>
        val start = row.toLong * width * 2
        loop(width)(i => out(offset + i) = data.half(start + i * 2L))
      case _ =>
        val levels = levelsOf(t.tpe)
        (row, out, offset) => range(t, row.toLong * width, width, out, offset, levels)

  def all(t: TensorInfo): Array[Float] =
    val out = new Array[Float](Math.toIntExact(t.elems))
    range(t, 0, out.length, out, 0)
    out

  /** Decodes `count` elements starting at element `start`. Both `start` and `count` must be
    * multiples of the format's block size.
    */
  def range(t: TensorInfo, start: Long, count: Int, out: Array[Float], outOff: Int): Unit =
    range(t, start, count, out, outOff, levelsOf(t.tpe))

  private val emptyLevels = Array.emptyByteArray
  private def levelsOf(tpe: GgmlType): Array[Byte] =
    if Leveled(tpe) then new Array[Byte](tpe.blockElems)
    else if Grouped(tpe) then new Array[Byte](GroupElems)
    else emptyLevels

  private[scallama] def range(t: TensorInfo, start: Long, count: Int, out: Array[Float], outOff: Int, q: Array[Byte]): Unit =
    val elems = t.tpe.blockElems
    require(start >= 0 && count >= 0 && start <= t.elems - count, s"${t.name}: range of $count elements at $start is outside the tensor")
    require(outOff >= 0 && outOff <= out.length - count, s"${t.name}: range of $count elements at $outOff is outside the output")
    require(start % elems == 0 && count % elems == 0, s"${t.name}: range is not aligned to $elems-element blocks")
    blocks(t, start, count, out, outOff, q)

  /** The same as `range`, for repeated whole blocks whose bounds the caller has checked at load. */
  private[scallama] def blocks(t: TensorInfo, start: Long, count: Int, out: Array[Float], outOff: Int, q: Array[Byte]): Unit =
    val elems = t.tpe.blockElems
    val bytes = t.tpe.blockBytes
    val seg   = t.data
    val first = start / elems * bytes

    inline def decodeGroups(at: Long, offset: Int): Unit =
      loop(elems / GroupElems) { g =>
        val scale = group(t.tpe, seg, at, g, q)
        loop(GroupElems)(i => out(offset + g * GroupElems + i) = scale * q(i))
      }

    inline def decodeLevels(format: GgmlType, at: Long, offset: Int): Unit =
      val scale = seg.half(at)
      levels(format, seg, at, q)
      loop(elems)(i => out(offset + i) = scale * q(i))

    loop(count / elems) { block =>
      val at = first + block.toLong * bytes
      val o  = outOff + block * elems
      t.tpe match
        case GgmlType.F32  => out(o) = seg.get(F32, at)
        case GgmlType.F16  => out(o) = seg.half(at)
        case GgmlType.BF16 => out(o) = java.lang.Float.intBitsToFloat((seg.get(I16, at) & 0xffff) << 16)
        case GgmlType.F8_E4M3 => out(o) = signedE4M3(seg.u8(at)) * t.factor(start + block)
        case GgmlType.MXFP4 => mxfp4(seg, at, out, o)
        case GgmlType.NVFP4 => nvfp4(seg, at, t.factor(start + block.toLong * elems), out, o)
        case GgmlType.IQ4_XS | GgmlType.IQ3_S => decodeGroups(at, o)
        case GgmlType.IQ2_XXS => iq2_xxs(seg, at, out, o)
        case GgmlType.IQ2_XS => iq2_xs(seg, at, out, o)
        case GgmlType.IQ2_S => iq2_s(seg, at, out, o)
        case GgmlType.IQ3_XXS => iq3_xxs(seg, at, out, o)
        case GgmlType.IQ1_M => iq1_m(seg, at, out, o)
        case GgmlType.Q8_0 => q8_0(seg, at, out, o)
        case GgmlType.Q2_K => q2_k(seg, at, out, o)
        case GgmlType.Q3_K => q3_k(seg, at, out, o)
        case GgmlType.Q4_K => q4_k(seg, at, out, o)
        case GgmlType.Q5_K => q5_k(seg, at, out, o)
        case GgmlType.Q6_K => q6_k(seg, at, out, o)
        case GgmlType.Q4_1 => q4_1(seg, at, out, o)
        case GgmlType.Q5_1 => q5_1(seg, at, out, o)
        case leveled => decodeLevels(leveled, at, o)
    }

  /** The formats whose weights are whole-number levels times one scale per block. The scale is
    * the block's first two bytes. Such a block can be written as Q8_0 blocks without loss.
    */
  val Leveled: Set[GgmlType] = Set(GgmlType.Q4_0, GgmlType.Q5_0, GgmlType.Q2_0, GgmlType.Q1_0, GgmlType.IQ4_NL)

  /** The formats whose blocks hold groups of `GroupElems` weights. Each group is whole-number
    * levels times a scale of its own. Such a group is one Q8_0 block, except for the rounding of
    * its scale, which has more bits than a float16.
    */
  val Grouped: Set[GgmlType] = Set(GgmlType.IQ4_XS, GgmlType.IQ3_S)
  val GroupElems = 32

  /** In Q5_0 and Q5_1 the fifth bits of all 32 weights share one word. */
  private inline def fifthBit(high: Int, index: Int): Int = ((high >>> index) & 1) << 4

  /** Reads the levels of the block of a leveled format at byte `b` into `q`. */
  def levels(tpe: GgmlType, s: MemorySegment, b: Long, q: Array[Byte]): Unit = tpe match
    // block_q4_0: half d; uint8 qs[16]: the low four bits are the first sixteen weights
    case GgmlType.Q4_0 =>
      loop(16) { j =>
        val both = s.u8(b + 2 + j)
        q(j) = ((both & 0xf) - 8).toByte
        q(j + 16) = ((both >> 4) - 8).toByte
      }
    // block_q5_0: half d; uint8 qh[4]; uint8 qs[16]: as Q4_0, with a fifth bit for each weight
    case GgmlType.Q5_0 =>
      val high = s.get(I32, b + 2)
      loop(16) { j =>
        val both = s.u8(b + 6 + j)
        q(j) = (((both & 0xf) | fifthBit(high, j)) - 16).toByte
        q(j + 16) = (((both >> 4) | fifthBit(high, j + 16)) - 16).toByte
      }
    // block_q2_0: half d; uint8 qs[16]: two bits per weight, for -1, 0, 1 and 2
    case GgmlType.Q2_0 => loop(64)(j => q(j) = (((s.u8(b + 2 + j / 4) >> (j % 4 * 2)) & 3) - 1).toByte)
    // block_q1_0: half d; uint8 qs[16]: one bit per weight, for -1 and 1
    case GgmlType.Q1_0 => loop(128)(j => q(j) = (if ((s.u8(b + 2 + j / 8) >> (j % 8)) & 1) == 1 then 1 else -1).toByte)
    // block_iq4_nl: as Q4_0, but four bits name one of sixteen levels that lie closer together near zero
    case GgmlType.IQ4_NL => unevenLevels(s, b + 2, q)
    case other         => throw IllegalArgumentException(s"$other is not levels times a scale")

  private[scallama] val UnevenLevels = Array[Byte](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

  /** The levels of the 32 weights in the 16 bytes at `qs`, the first sixteen in the low four bits. */
  private def unevenLevels(s: MemorySegment, qs: Long, q: Array[Byte]): Unit =
    loop(16) { j =>
      val both = s.u8(qs + j)
      q(j) = UnevenLevels(both & 0xf)
      q(j + 16) = UnevenLevels(both >> 4)
    }

  /** The scale of group `g` of the IQ4_XS block at byte `b`. */
  private[scallama] def scaleXs(s: MemorySegment, b: Long, g: Int): Float =
    val high = (s.get(I16, b + 2) >>> (2 * g)) & 3
    val low  = (s.u8(b + 4 + g / 2) >>> (4 * (g % 2))) & 15
    s.half(b) * ((high << 4 | low) - 32)

  /** Reads the levels of group `g` of the block of a grouped format at byte `b` into `q`,
    * and returns their scale.
    */
  def group(tpe: GgmlType, s: MemorySegment, b: Long, g: Int, q: Array[Byte]): Float = tpe match
    // block_iq4_xs: half d; uint16 with the two high bits of each of eight scales; four bytes with
    // the four low bits of each; uint8 qs[128]. A six-bit scale stands for -32 to 31.
    case GgmlType.IQ4_XS =>
      unevenLevels(s, b + 8 + 16 * g, q)
      scaleXs(s, b, g)
    // block_iq3_s: half d; uint8 qs[64]: a codebook point for every four weights;
    // uint8 qh[8]: the ninth bit of each point; uint8 signs[32]: one bit per weight; and
    // uint8 scales[4]: four bits per group, for the odd numbers 1 to 31.
    case GgmlType.IQ3_S =>
      val ninth = s.u8(b + 66 + g)
      loop(8) { k =>
        val point = Codebook.IQ3_S(s.u8(b + 2 + 8 * g + k) | ((ninth >>> k) & 1) << 8)
        val signs = s.u8(b + 74 + 4 * g + k / 2) >>> (4 * (k % 2))
        loop(4) { i =>
          val level = 2 * ((point >>> (3 * i)) & 7) + 1
          q(4 * k + i) = (if ((signs >>> i) & 1) == 1 then -level else level).toByte
        }
      }
      s.half(b) * (2 * ((s.u8(b + 106 + g / 2) >>> (4 * (g % 2))) & 15) + 1)
    case other => throw IllegalArgumentException(s"$other has no groups of levels")

  // The sign bits of ksigns_iq2xs: a 7-bit index plus the parity of its bits as the top bit.
  private def signs(index: Int): Int = index | ((Integer.bitCount(index) & 1) << 7)
  private def signed(value: Float, signs: Int, bit: Int): Float =
    value * (if ((signs >>> bit) & 1) == 1 then -1f else 1f)

  private inline def unpackIq2(grid: Long, sign: Int, scale: Float, out: Array[Float], start: Int): Unit =
    loop(8) { j =>
      val level = ((grid >>> (8 * j)) & 0xffL).toInt
      out(start + j) = signed(scale * level.toFloat, sign, j)
    }

  // block_iq2_xxs: half d; uint8 qs[64]: four grid bytes and four sign bytes for each group of 32 weights.
  private def iq2_xxs(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    loop(8) { ib =>
      val at = b + 2 + 8L * ib
      val aux0 = s.get(I32, at)
      val aux1 = s.get(I32, at + 4)
      val db = d * (0.5f + (aux1 >>> 28).toFloat) * 0.25f
      loop(4) { l =>
        val grid = Codebook.IQ2_XXS((aux0 >>> (8 * l)) & 0xff)
        val sign = signs((aux1 >>> (7 * l)) & 127)
        unpackIq2(grid, sign, db, out, o + 32 * ib + 8 * l)
      }
    }

  // block_iq2_xs: half d; uint16 qs[32]; uint8 scales[8].
  private def iq2_xs(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    loop(8) { ib =>
      val sc = s.u8(b + 66 + ib)
      val db0 = d * (0.5f + (sc & 0xf)) * 0.25f
      val db1 = d * (0.5f + (sc >>> 4)) * 0.25f
      loop(4) { l =>
        val q = s.get(I16, b + 2 + 2L * (4 * ib + l)) & 0xffff
        val grid = Codebook.IQ2_XS(q & 511)
        val sign = signs(q >>> 9)
        val db = if l < 2 then db0 else db1
        unpackIq2(grid, sign, db, out, o + 32 * ib + 8 * l)
      }
    }

  // block_iq2_s: half d; uint8 qs[64] (the last 32 are signs); uint8 qh[8]; uint8 scales[8].
  private def iq2_s(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    loop(8) { ib =>
      val sc = s.u8(b + 74 + ib)
      val db0 = d * (0.5f + (sc & 0xf)) * 0.25f
      val db1 = d * (0.5f + (sc >>> 4)) * 0.25f
      val high = s.u8(b + 66 + ib)
      loop(4) { l =>
        val q = s.u8(b + 2 + 4 * ib + l) | ((high << (8 - 2 * l)) & 0x300)
        val sign = s.u8(b + 34 + 4 * ib + l)
        val grid = Codebook.IQ2_S(q)
        val db = if l < 2 then db0 else db1
        unpackIq2(grid, sign, db, out, o + 32 * ib + 8 * l)
      }
    }

  // block_iq3_xxs: half d; uint8 qs[64]; uint8 scales_and_signs[32].
  private def iq3_xxs(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    loop(8) { ib =>
      val qs = b + 2 + 8L * ib
      val aux = s.get(I32, b + 66 + 4L * ib)
      val db = d * (0.5f + (aux >>> 28).toFloat) * 0.5f
      loop(4) { l =>
        val sign = signs((aux >>> (7 * l)) & 127)
        val g1 = Codebook.IQ3_XXS(s.u8(qs + 2 * l))
        val g2 = Codebook.IQ3_XXS(s.u8(qs + 2 * l + 1))
        loop(4) { j =>
          out(o + 32 * ib + 8 * l + j) = signed(db * ((g1 >>> (8 * j)) & 0xff).toFloat, sign, j)
          out(o + 32 * ib + 8 * l + 4 + j) = signed(db * ((g2 >>> (8 * j)) & 0xff).toFloat, sign, j + 4)
        }
      }
    }

  // block_iq1_m: uint8 qs[32]; uint8 qh[16]; uint16 scales[4]. A point names eight weights of -1, 0
  // or 1, with eight bits in qs and three in qh. The fourth bit of that nibble in qh moves all
  // eight weights by an eighth: up, or down when it is set. The top four bits of the four scale
  // words together form a half-precision number; the other twelve bits of each word are four
  // three-bit scales. Each scale is an odd number from 1 to 15 and applies to sixteen weights.
  private def iq1_m(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = scaleOf1M(s, b)
    loop(32) { l =>
      val high  = s.u8(b + 32 + l / 2) >>> (4 * (l % 2))
      val grid  = Codebook.IQ1_M(s.u8(b + l) | (high & 7) << 8)
      val move  = if (high & 8) == 0 then 0.125f else -0.125f
      val scale = d * (2 * ((s.get(I16, b + 48 + 2 * (l / 8)) >>> (3 * (l / 2 % 4))) & 7) + 1)
      loop(8)(j => out(o + 8 * l + j) = scale * (((grid >>> (2 * j)) & 3) - 1 + move))
    }

  /** The top four bits of each scale word form one float16 scale for the IQ1_M block. */
  private[scallama] def scaleOf1M(s: MemorySegment, b: Long): Float =
    inline def nibble(i: Int): Int = ((s.get(I16, b + 48 + 2 * i) & 0xf000) >>> 12) << (4 * i)
    val bits = nibble(0) | nibble(1) | nibble(2) | nibble(3)
    java.lang.Float.float16ToFloat(bits.toShort)

  // block_q4_1: half d; half m; uint8 qs[16]
  private def q4_1(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    val m = s.half(b + 2)
    loop(16) { j =>
      val both = s.u8(b + 4 + j)
      out(o + j) = d * (both & 0xf) + m
      out(o + j + 16) = d * (both >> 4) + m
    }

  // block_q5_1: half d; half m; uint8 qh[4]; uint8 qs[16]
  private def q5_1(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    val m = s.half(b + 2)
    val high = s.get(I32, b + 4)
    loop(16) { j =>
      val both = s.u8(b + 8 + j)
      out(o + j) = d * ((both & 0xf) | fifthBit(high, j)) + m
      out(o + j + 16) = d * ((both >> 4) | fifthBit(high, j + 16)) + m
    }

  // E8M0 has no zero exponent sentinel. Even the byte zero denotes a power of two.
  private val mxScales = Array.tabulate(256)(e => if e == 255 then Float.NaN else Math.scalb(1f, e - 127))
  private val mxLevels = Array(0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f, -0f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f)

  // The low nibbles form the first half of a GGML row block, the high nibbles its second.
  private def mxfp4(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val scale = mxScales(s.u8(b))
    loop(16) { i =>
      val packed = s.u8(b + 1 + i)
      out(o + i) = scale * mxLevels(packed & 15)
      out(o + 16 + i) = scale * mxLevels(packed >>> 4)
    }

  // The scales of NVFP4 are bytes with four exponent bits and three fraction bits (E4M3),
  // without a sign: the sign bit is not looked at. The one byte that is not a number counts as
  // zero, as in ggml.
  private val nvScales = Array.tabulate(256) { e =>
    val (exponent, fraction) = ((e >> 3) & 15, e & 7)
    if (e & 127) == 127 then 0f else if exponent == 0 then Math.scalb(fraction.toFloat, -9) else Math.scalb(8f + fraction, exponent - 10)
  }

  // Signed E4M3 uses the same finite magnitudes, with a sign even for zero.
  // The two codes whose low seven bits are all set represent NaN.
  private def signedE4M3(code: Int): Float =
    if (code & 127) == 127 then Float.NaN else if code >= 128 then -nvScales(code) else nvScales(code)

  /** The scale of NVFP4 at byte `at`. */
  private[scallama] def scaleNv(s: MemorySegment, at: Long): Float = nvScales(s.u8(at))

  // MXFP4's levels, but ggml has no negative zero here.
  private val nvLevels = mxLevels.map(_ + 0f)

  // block_nvfp4: uint8 d[4]: a scale for every sixteen weights; uint8 qs[32]: MXFP4's levels,
  // with the first eight of each sixteen in the low nibbles.
  private def nvfp4(s: MemorySegment, b: Long, factor: Float, out: Array[Float], o: Int): Unit =
    loop(4) { g =>
      val scale = factor * scaleNv(s, b + g)
      loop(8) { i =>
        val packed = s.u8(b + 4 + 8 * g + i)
        out(o + 16 * g + i) = scale * nvLevels(packed & 15)
        out(o + 16 * g + 8 + i) = scale * nvLevels(packed >>> 4)
      }
    }

  // block_q8_0: half d; int8 qs[32]
  private def q8_0(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    loop(GgmlType.Q8Values)(i => out(o + i) = d * s.s8(b + GgmlType.Q8ScaleBytes + i))

  // Four consecutive groups of 32 weights share the same bytes, two bits per group.
  // Each half group of 16 weights has its own scale and minimum.
  private def q2_k(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b + 80)
    val dmin = s.half(b + 82)
    loop(16) { run =>
      val packed = s.u8(b + run)
      val scale = d * (packed & 15)
      val minimum = dmin * (packed >>> 4)
      val low = b + 16 + 32 * (run / 8) + 16 * (run % 2)
      val shift = 2 * (run / 2 % 4)
      loop(16) { i =>
        out(o + 16 * run + i) = scale * ((s.u8(low + i) >>> shift) & 3) - minimum
      }
    }

  // Q3_K has signed six-bit scales. All eight groups use the same 32 mask bytes,
  // with one bit per group. A clear bit subtracts four from the two low bits.
  private def q3_k(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b + 108)
    loop(16) { run =>
      val lo = (s.u8(b + 96 + run % 8) >>> (4 * (run / 8))) & 15
      val hi = (s.u8(b + 104 + run % 4) >>> (2 * (run / 4))) & 3
      val scale = d * (lo + 16 * hi - 32)
      val mask = b + 16 * (run % 2)
      val low = mask + 32 + 32 * (run / 8)
      val group = run / 2
      val shift = 2 * (group % 4)
      loop(16) { i =>
        val level = (s.u8(low + i) >>> shift) & 3
        val sign = if (s.u8(mask + i) & (1 << group)) == 0 then 4 else 0
        out(o + 16 * run + i) = scale * (level - sign)
      }
    }

  // Q4_K and Q5_K share a header of twelve bytes. It packs eight 6-bit scales and eight 6-bit
  // minimums, one of each per group of 32 weights.

  /** Scale number `j` of the header at `sc`. */
  private[scallama] inline def scaleK4(s: MemorySegment, sc: Long, j: Int): Int =
    if j < 4 then s.u8(sc + j) & 63
    else (s.u8(sc + j + 4) & 0xf) | ((s.u8(sc + j - 4) >> 6) << 4)

  /** Minimum number `j` of the header at `sc`. */
  private[scallama] inline def minK4(s: MemorySegment, sc: Long, j: Int): Int =
    if j < 4 then s.u8(sc + j + 4) & 63
    else (s.u8(sc + j + 4) >> 4) | ((s.u8(sc + j) >> 6) << 4)

  /** Calls `body` for each of the four groups of 64 weights of a block whose header is at
    * `sc`. It passes the group, and the scale and offset of each of its two halves.
    */
  private[scallama] inline def groupsK4(s: MemorySegment, d: Float, dmin: Float, sc: Long)(inline body: (Int, Float, Float, Float, Float) => Unit): Unit =
    // The first four values are the low six bits of four bytes.
    // The upper bits of those bytes complete the last four packed nibbles.
    def unpack(first: Int, nibbles: Int): Long =
      val last = (nibbles & 0x0f0f0f0f) | ((first >>> 2) & 0x30303030)
      (first & 0x3f3f3f3fL) | (last.toLong << 32)
    val both = s.get(I32, sc + 8)
    val scales = unpack(s.get(I32, sc), both)
    val minima = unpack(s.get(I32, sc + 4), both >>> 4)
    loop(4) { g =>
      val scale = (scales >>> (16 * g)).toInt
      val offset = (minima >>> (16 * g)).toInt
      body(g, d * (scale & 63), dmin * (offset & 63), d * ((scale >>> 8) & 63), dmin * ((offset >>> 8) & 63))
    }

  // Both formats start with d and dmin (two halves) and 12 packed scale bytes.
  // Q4_K stores the 128 bytes of nibbles at offset 16. Q5_K inserts
  // 32 bytes with one high bit per weight, which moves the nibbles to 48.
  private def q4_k(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    nibbles(s, b, out, o, fifth = false)

  private def q5_k(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    nibbles(s, b, out, o, fifth = true)

  private inline def nibbles(s: MemorySegment, b: Long, out: Array[Float], o: Int, inline fifth: Boolean): Unit =
    val qs = b + (inline if fifth then 48 else 16)
    groupsK4(s, s.half(b), s.half(b + 2), b + 4) { (g, d1, m1, d2, m2) =>
      loop(0, 32, 8) { first =>
        val packed = s.get(I64, qs + 32 * g + first)
        val high = inline if fifth then s.get(I64, b + 16 + first) >>> (2 * g) else 0L
        val y = o + 64 * g + first
        loop(8) { i =>
          val q = (packed >>> (8 * i)).toInt
          val h = (high >>> (8 * i)).toInt
          out(y + i) = d1 * ((q & 15) | ((h & 1) << 4)) - m1
          out(y + 32 + i) = d2 * (((q >>> 4) & 15) | ((h & 2) << 3)) - m2
        }
      }
    }

  // block_q6_K: uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d
  private def q6_k(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b + 208)
    loop(2) { n => // half block of 128 weights
      val ql = b + 64 * n
      val qh = b + 128 + 32 * n
      val scales = s.get(I64, b + 192 + 8 * n)
      val y  = o + 128 * n
      loop(0, 32, 8) { first =>
        val factors = scales >>> (8 * (first / 16))
        val d0 = d * factors.toByte
        val d1 = d * (factors >>> 16).toByte
        val d2 = d * (factors >>> 32).toByte
        val d3 = d * (factors >>> 48).toByte
        val high = s.get(I64, qh + first)
        val low  = s.get(I64, ql + first)
        val next = s.get(I64, ql + first + 32)
        loop(8) { i =>
          val shift = 8 * i
          val h = (high >>> shift).toInt
          val a = (low >>> shift).toInt
          val c = (next >>> shift).toInt
          val at = y + first + i
          // Combine a low nibble with the matching pair of high bits.
          inline def weight(four: Int, bit: Int): Int = ((four & 15) | (((h >>> bit) & 3) << 4)) - 32
          out(at) = d0 * weight(a, 0)
          out(at + 32) = d1 * weight(c, 2)
          out(at + 64) = d2 * weight(a >>> 4, 4)
          out(at + 96) = d3 * weight(c >>> 4, 6)
        }
      }
    }
