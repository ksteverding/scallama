package scallama.cpu

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{IntVector, ShortVector, VectorOperators as Op}
import scala.annotation.tailrec
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.MulAdd

/** Sixteen adjacent byte pairs fit a 256-bit short vector. Expanding the activation's
  * even and odd bytes once saves three shifts in every output row. Only the activation
  * takes extra space. Weight rows retain their GGUF layout and size.
  */
private[cpu] final class Q8VectorRow(cols: Int, groupSize: Int = 256) extends QuantizedInput:
  import Q8VectorRow.*
  require(cols > 0 && cols % 256 == 0 && (groupSize == 32 || groupSize == 256))
  private val pairs = new Array[Short](cols)
  private val scales = new Array[Float](cols / groupSize)
  private val sums = new Array[Int](cols / 32)

  def pack(x: Array[Float], at: Int): Unit =
    QuantizedInput.pack(x, at, cols, groupSize)(
      (b, d) => scales(b) = d,
      (i, q) => pairs((i & ~31) + (i & 1) * 16 + (i & 31) / 2) = q.toShort,
      (g, total) =>
        val j = g / 2
        if (g & 1) == 0 then sums(j) = total else sums(j) += total)

  // A pair of products fits int16 even for signed Q6. Sign-extend the two halves
  // before adding: a sub-block scale times their sum needs int32.
  private inline def product(even: ShortVector, odd: ShortVector, at: Int): IntVector =
    val p = even.mul(ShortVector.fromArray(shorts, pairs, at))
      .add(odd.mul(ShortVector.fromArray(shorts, pairs, at + 16))).reinterpretAsInts()
    p.lanewise(Op.LSHL, 16).lanewise(Op.ASHR, 16).add(p.lanewise(Op.ASHR, 16))

  private inline def four(s: MemorySegment, b: Long, at: Int, g: Int): IntVector =
    val p = load(s, b + 16 + g * 32)
    val low = product(p.and(15.toShort), p.lanewise(Op.LSHR, 8).and(15.toShort), at + g * 64)
    val high = product(p.lanewise(Op.LSHR, 4).and(15.toShort), p.lanewise(Op.LSHR, 12), at + g * 64 + 32)
    low.mul(Dequant.scaleK4(s, b + 4, 2 * g)).add(high.mul(Dequant.scaleK4(s, b + 4, 2 * g + 1)))

  private inline def group(s: MemorySegment, b: Long, at: Int, side: Int, lo: ShortVector, hi: ShortVector, inline j: Int): IntVector =
    val bits = lo.and(0x0f0f.toShort).or(hi.and(0x3030.toShort))
    val signed = product(bits.and(63.toShort).sub(32.toShort), bits.lanewise(Op.LSHR, 8).sub(32.toShort), at + side * 128 + j * 32)
    val sc = b + 192 + side * 8 + 2 * j
    val scale = IntVector.broadcast(ints, s.get(ValueLayout.JAVA_BYTE, sc).toInt)
    signed.mul(scale.blend(s.get(ValueLayout.JAVA_BYTE, sc + 1).toInt, upper))

  // Each half has its own low and high planes. A primitive result keeps the
  // large expression small enough for C2 to eliminate the intermediate arrays.
  private def half6(s: MemorySegment, b: Long, at: Int, side: Int): Int =
    val a = load(s, b + side * 64)
    val c = load(s, b + side * 64 + 32)
    val h = load(s, b + 128 + side * 32)
    val first = group(s, b, at, side, a, h.lanewise(Op.LSHL, 4), 0).add(group(s, b, at, side, c, h.lanewise(Op.LSHL, 2), 1))
    val second = group(s, b, at, side, a.lanewise(Op.LSHR, 4), h, 2).add(group(s, b, at, side, c.lanewise(Op.LSHR, 4), h.lanewise(Op.LSHR, 2), 3))
    first.add(second).reduceLanes(Op.ADD)

  def dot(tensor: TensorInfo, row: Long, worker: Int): Float =
    val base = tensor.tpe.byteSize(row * cols)
    if groupSize == 32 then fine(tensor, base, 0, 0f)
    else if tensor.tpe == GgmlType.Q4_K then dot4(tensor.data, base, 0, 0f)
    else dot6(tensor.data, base, 0, 0f)

  // A primitive method boundary lets C2 compile the complete block independently
  // of the row loop and eliminate its temporary vectors.
  private[cpu] def levels4(s: MemorySegment, b: Long, at: Int): Int =
    val first = four(s, b, at, 0).add(four(s, b, at, 1))
    val second = four(s, b, at, 2).add(four(s, b, at, 3))
    first.add(second).reduceLanes(Op.ADD)

  private[cpu] def minimum4(s: MemorySegment, b: Long, at: Int): Int =
    val m = s.get(i32, b + 8)
    val mix = s.get(i32, b + 12)
    val lo = m & 0x3f3f3f3f
    val hi = ((m >>> 2) & 0x30303030) | ((mix >>> 4) & 0x0f0f0f0f)
    inline def terms(word: Int, start: Int) =
      (word & 255) * sums(start) + ((word >>> 8) & 255) * sums(start + 1) +
        ((word >>> 16) & 255) * sums(start + 2) + (word >>> 24) * sums(start + 3)
    terms(lo, at / 32) + terms(hi, at / 32 + 4)

  private[cpu] inline def levels6(s: MemorySegment, b: Long, at: Int): Int =
    half6(s, b, at, 0) + half6(s, b, at, 1)

  @tailrec private def dot4(s: MemorySegment, base: Long, block: Int, sum: Float): Float =
    if block == scales.length then sum
    else
      val b = base + block * 144L
      val p = levels4(s, b, block * 256)
      val correction = minimum4(s, b, block * 256)
      // Even the largest Q6 block sum, 256 products of 32 × 127 × 128, fits int32.
      val scaled = MulAdd(half(s, b) * scales(block), p.toFloat, sum)
      dot4(s, base, block + 1, MulAdd(-half(s, b + 2) * scales(block), correction.toFloat, scaled))

  @tailrec private def dot6(s: MemorySegment, base: Long, block: Int, sum: Float): Float =
    if block == scales.length then sum
    else
      val b = base + block * 210L
      val p = levels6(s, b, block * 256)
      val d = half(s, b + 208)
      val scale = d * scales(block)
      // A pair of finite scales can overflow before the integer sum makes its contribution zero.
      val next = if scale.isInfinite then MulAdd(d.toDouble * scales(block), p.toDouble, sum.toDouble).toFloat
        else MulAdd(scale, p.toFloat, sum)
      dot6(s, base, block + 1, next)

  private[cpu] def group4(s: MemorySegment, b: Long, at: Int, g: Int): Int =
    val p = load(s, b + 16 + g / 2 * 32)
    val v = if (g & 1) == 0 then product(p.and(15.toShort), p.lanewise(Op.LSHR, 8).and(15.toShort), at)
      else product(p.lanewise(Op.LSHR, 4).and(15.toShort), p.lanewise(Op.LSHR, 12), at)
    v.reduceLanes(Op.ADD) * Dequant.scaleK4(s, b + 4, g)

  private[cpu] def group6(s: MemorySegment, b: Long, at: Int, g: Int): Int =
    val side = g / 4
    val lo = load(s, b + side * 64 + (g & 1) * 32)
    val hi = load(s, b + 128 + side * 32)
    val dots = (g & 3) match
      case 0 => group(s, b, at, side, lo, hi.lanewise(Op.LSHL, 4), 0)
      case 1 => group(s, b, at, side, lo, hi.lanewise(Op.LSHL, 2), 1)
      case 2 => group(s, b, at, side, lo.lanewise(Op.LSHR, 4), hi, 2)
      case _ => group(s, b, at, side, lo.lanewise(Op.LSHR, 4), hi.lanewise(Op.LSHR, 2), 3)
    dots.reduceLanes(Op.ADD)

  @tailrec private def fine(t: TensorInfo, base: Long, g: Int, sum: Float): Float =
    if g == scales.length then sum
    else
      val b = base + (g / 8) * t.tpe.blockBytes.toLong
      val k = g & 7
      val value = if t.tpe == GgmlType.Q4_K then
        val q = group4(t.data, b, g * 32, k)
        val m = sums(g) * Dequant.minK4(t.data, b + 4, k)
        MulAdd(half(t.data, b), q.toFloat, -half(t.data, b + 2) * m)
      else half(t.data, b + 208) * group6(t.data, b, (g & ~7) * 32, k)
      fine(t, base, g + 1, MulAdd(value, scales(g), sum))

private object Q8VectorRow:
  private val shorts = ShortVector.SPECIES_256
  private val ints = IntVector.SPECIES_256
  private val upper = ints.indexInRange(0, 4).not()
  private val i32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private val i16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private inline def half(s: MemorySegment, at: Long): Float = java.lang.Float.float16ToFloat(s.get(i16, at))
  private inline def load(s: MemorySegment, at: Long): ShortVector = ShortVector.fromMemorySegment(shorts, s, at, LITTLE_ENDIAN)
