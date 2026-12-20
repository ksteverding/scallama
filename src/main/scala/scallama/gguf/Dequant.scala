// The block layouts and decoding rules are those defined by ggml (MIT License); see NOTICE.
package scallama.gguf

import scallama.loop
import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder

/** Host-side decoding of ggml tensor formats to 32-bit floats.
  *
  * This is the reference implementation of the quantization formats. The CUDA kernels in
  * `resources/kernels` implement the same layouts and are tested against it.
  */
object Dequant:
  private val I8  = ValueLayout.JAVA_BYTE
  private val I16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  private val I32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  private val I64 = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  private val F32 = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)

  // Reads at a byte offset of the mapped file.
  extension (s: MemorySegment)
    private inline def u8(at: Long): Int     = s.get(I8, at) & 0xff
    private inline def s8(at: Long): Int     = s.get(I8, at).toInt
    private inline def half(at: Long): Float = java.lang.Float.float16ToFloat(s.get(I16, at))

  /** Decodes row `row` of a matrix (or the whole of a vector when `row` is 0). */
  def row(t: TensorInfo, row: Int, out: Array[Float], outOff: Int = 0): Unit =
    range(t, row.toLong * t.cols, t.cols, out, outOff)

  trait RowReader:
    def apply(row: Int, out: Array[Float], offset: Int): Unit

  /** A mapped table read repeatedly by one worker. Choose the conversion once, and retain
    * the scratch for quantized formats that unpack their levels before multiplying.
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
        val levels = if Leveled.contains(t.tpe) then new Array[Byte](t.tpe.blockElems) else emptyLevels
        (row, out, offset) => range(t, row.toLong * width, width, out, offset, levels)

  def all(t: TensorInfo): Array[Float] =
    val out = new Array[Float](Math.toIntExact(t.elems))
    range(t, 0, out.length, out, 0)
    out

  /** Decodes `count` elements starting at element `start`. Both must be multiples of the
    * format's block size.
    */
  def range(t: TensorInfo, start: Long, count: Int, out: Array[Float], outOff: Int): Unit =
    range(t, start, count, out, outOff, if Leveled.contains(t.tpe) then new Array[Byte](t.tpe.blockElems) else emptyLevels)

  private val emptyLevels = Array.emptyByteArray

  private[scallama] def range(t: TensorInfo, start: Long, count: Int, out: Array[Float], outOff: Int, q: Array[Byte]): Unit =
    val elems = t.tpe.blockElems
    require(start >= 0 && count >= 0 && start <= t.elems - count, s"${t.name}: range of $count elements at $start is outside the tensor")
    require(outOff >= 0 && outOff <= out.length - count, s"${t.name}: range of $count elements at $outOff is outside the output")
    require(start % elems == 0 && count % elems == 0, s"${t.name}: range is not aligned to $elems-element blocks")
    blocks(t, start, count, out, outOff, q)

  /** As range, for repeated whole blocks whose bounds the caller has checked at load. */
  private[scallama] def blocks(t: TensorInfo, start: Long, count: Int, out: Array[Float], outOff: Int, q: Array[Byte]): Unit =
    val elems = t.tpe.blockElems
    val bytes = t.tpe.blockBytes
    val seg   = t.data
    val first = start / elems * bytes
    loop(count / elems) { block =>
      val at = first + block.toLong * bytes
      val o  = outOff + block * elems
      t.tpe match
        case GgmlType.F32  => out(o) = seg.get(F32, at)
        case GgmlType.F16  => out(o) = seg.half(at)
        case GgmlType.BF16 => out(o) = java.lang.Float.intBitsToFloat((seg.get(I16, at) & 0xffff) << 16)
        case GgmlType.MXFP4 => mxfp4(seg, at, out, o)
        case GgmlType.Q8_0 => q8_0(seg, at, out, o)
        case GgmlType.Q2_K => q2_k(seg, at, out, o)
        case GgmlType.Q3_K => q3_k(seg, at, out, o)
        case GgmlType.Q4_K => q4_k(seg, at, out, o)
        case GgmlType.Q5_K => q5_k(seg, at, out, o)
        case GgmlType.Q6_K => q6_k(seg, at, out, o)
        case GgmlType.Q4_1 => q4_1(seg, at, out, o)
        case GgmlType.Q5_1 => q5_1(seg, at, out, o)
        case leveled =>
          val d = seg.half(at)
          levels(leveled, seg, at, q)
          loop(elems)(i => out(o + i) = d * q(i))
    }

  /** The formats whose weights are whole-number levels times one scale per block, which is the
    * block's first two bytes: such a block can be written as Q8_0 blocks without loss.
    */
  val Leveled: Set[GgmlType] = Set(GgmlType.Q4_0, GgmlType.Q5_0, GgmlType.Q2_0, GgmlType.Q1_0)

  /** The levels of the block of a leveled format at byte `b`, into `q`. */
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
        q(j) = (((both & 0xf) | ((high >>> j) & 1) << 4) - 16).toByte
        q(j + 16) = (((both >> 4) | ((high >>> (j + 16)) & 1) << 4) - 16).toByte
      }
    // block_q2_0: half d; uint8 qs[16]: two bits per weight, for -1, 0, 1 and 2
    case GgmlType.Q2_0 => loop(64)(j => q(j) = (((s.u8(b + 2 + j / 4) >> (j % 4 * 2)) & 3) - 1).toByte)
    // block_q1_0: half d; uint8 qs[16]: one bit per weight, for -1 and 1
    case GgmlType.Q1_0 => loop(128)(j => q(j) = (if ((s.u8(b + 2 + j / 8) >> (j % 8)) & 1) == 1 then 1 else -1).toByte)
    case other         => throw IllegalArgumentException(s"$other is not levels times a scale")

  // block_q4_1: half d; half m; uint8 qs[16]
  private def q4_1(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val (d, m) = (s.half(b), s.half(b + 2))
    loop(16) { j =>
      val both = s.u8(b + 4 + j)
      out(o + j) = d * (both & 0xf) + m
      out(o + j + 16) = d * (both >> 4) + m
    }

  // block_q5_1: half d; half m; uint8 qh[4]; uint8 qs[16]
  private def q5_1(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val (d, m) = (s.half(b), s.half(b + 2))
    val high   = s.get(I32, b + 4)
    loop(16) { j =>
      val both = s.u8(b + 8 + j)
      out(o + j) = d * ((both & 0xf) | ((high >>> j) & 1) << 4) + m
      out(o + j + 16) = d * ((both >> 4) | ((high >>> (j + 16)) & 1) << 4) + m
    }

  // E8M0 has no zero exponent sentinel. Even byte zero denotes a power of two.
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

  // block_q8_0: half d; int8 qs[32]
  private def q8_0(s: MemorySegment, b: Long, out: Array[Float], o: Int): Unit =
    val d = s.half(b)
    loop(32)(i => out(o + i) = d * s.s8(b + 2 + i))

  // Four consecutive groups of 32 share the same bytes, two bits per group.
  // Each half group of 16 has its own scale and minimum.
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

  // Q3_K has signed six-bit scales. All eight groups use the same 32 mask
  // bytes, one bit per group. A clear bit subtracts four from the two low bits.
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

  // Q4_K and Q5_K share a header of twelve bytes that packs eight 6-bit scales and eight 6-bit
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
    * `sc`: with the group and the scale and offset of its two halves.
    */
  private[scallama] inline def groupsK4(s: MemorySegment, d: Float, dmin: Float, sc: Long)(inline body: (Int, Float, Float, Float, Float) => Unit): Unit =
    // The first four values are the low six bits of four bytes.
    // Their upper bits complete the last four packed nibbles.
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

  // Both formats start with d, dmin (two halves) and 12 packed scale bytes.
  // Q4_K stores the 128 bytes of nibbles at offset 16. Q5_K inserts
  // 32 bytes with one high bit per weight, moving the nibbles to 48.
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
