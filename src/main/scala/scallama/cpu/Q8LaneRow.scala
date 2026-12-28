package scallama.cpu

import ExpertPacking.{Q4Bytes, Q6Bytes}
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{ByteVector, FloatVector, IntVector, ShortVector, VectorOperators as Op}
import scala.annotation.tailrec
import scallama.gguf.{GgmlType, TensorInfo}
import scallama.{loop, MulAddLanes}

/** After widening, each lane holds one group of 32 weights. The block result is a
  * primitive value, so C2 can eliminate temporary vectors independently of the loop over
  * weight blocks.
  */
private[cpu] final class Q8LaneRow(cols: Int, groupSize: Int) extends QuantizedInput:
  require(cols > 0 && cols % 256 == 0 && (groupSize == 32 || groupSize == 256))
  // Each input workspace has one shared allocation. Its block slices keep it alive on every worker.
  private[cpu] val storage = Arena.ofAuto().allocate(cols / 256 * LaneBlock.Bytes.toLong, 64)
  private[cpu] val blocks = Array.tabulate(cols / 256)(i => new LaneBlock(storage.asSlice(i * LaneBlock.Bytes.toLong, LaneBlock.Bytes)))

  def pack(x: Array[Float], at: Int): Unit =
    QuantizedInput.pack(x, at, cols, groupSize)(
      (g, d) => if groupSize == 256 then loop(8)(j => blocks(g).scale(j, d))
        else blocks(g / 8).scale(g & 7, d),
      (i, q) => blocks(i / 256).code(i & 255, q),
      (g, total) => blocks(g / 16).sum(g & 15, total))

  def dot(t: TensorInfo, row: Long, worker: Int): Float =
    val base = row * blocks.length
    if t.tpe == GgmlType.Q4_K then dot4(t.data, base * Q4Bytes, 0, 0f)
    else dot6(t.data, base * Q6Bytes, 0, 0f)

  @tailrec private def dot4(s: MemorySegment, b: Long, i: Int, sum: Float): Float =
    if i == blocks.length then sum else dot4(s, b + Q4Bytes, i + 1, sum + blocks(i).part4(s, b))

  @tailrec private def dot6(s: MemorySegment, b: Long, i: Int, sum: Float): Float =
    if i == blocks.length then sum else dot6(s, b + Q6Bytes, i + 1, sum + blocks(i).part6(s, b))

private[cpu] final class LaneBlock(val data: MemorySegment):
  import LaneBlock.*
  def scale(group: Int, d: Float): Unit = data.set(f32, Scales + 4L * group, d)

  def code(i: Int, q: Int): Unit =
    val lane = i / 16
    data.set(i16, (i & 15) * 32L + lane * 2, q.toShort)
    val pos = Offsets + (i & 8) * 4L + lane * 2
    val previous = if (i & 7) == 0 then 0 else data.get(i16, pos).toInt
    data.set(i16, pos, (previous - 32 * q).toShort)

  def sum(group: Int, total: Int): Unit =
    val pos = Sums + (group / 2) * 4L
    data.set(i32, pos, if (group & 1) == 0 then total else data.get(i32, pos) + total)

  // When HotSpot shifts short lanes, it first moves the count into a register. A shift
  // of dwords takes the count as an immediate. The mask removes the bits that crossed
  // into the next lane.
  private inline def four(w: MemorySegment, b: Int, x: MemorySegment, at: Int): ShortVector =
    val p = load(w, b)
    val d = p.reinterpretAsInts()
    val a = p.and(15.toShort).mul(load(x, at))
    val c = low(d, 4, 15).mul(load(x, at + 32))
    val e = low(d, 8, 15).mul(load(x, at + 64))
    a.add(c).add(e.add(low(d, 12, 15).mul(load(x, at + 96))))

  inline def levels4(w: MemorySegment, x: MemorySegment): IntVector =
    val a = four(w, 0, x, 0).add(four(w, 32, x, 128))
    val c = four(w, 64, x, 256).add(four(w, 96, x, 384))
    scaled4(scaleBytes(w, 128), a.add(c))

  // Eight unsigned products together with their precomputed centering correction can
  // wrap in a 16-bit word. The centered result fits in a signed short (8 * 32 * 127)
  // before it is widened.
  private inline def eight(w: MemorySegment, b: Int, x: MemorySegment, at: Int): IntVector =
    val a = load(w, b)
    val c = load(w, b + 32)
    val e = load(w, b + 64)
    val ai = a.reinterpretAsInts()
    val ci = c.reinterpretAsInts()
    val ei = e.reinterpretAsInts()
    // A level that straddles two 16-bit words takes its high bits from the second word.
    // It masks those bits before the left shift.
    val p0 = a.and(63.toShort).mul(load(x, at))
    val p1 = low(ai, 6, 63).mul(load(x, at + 32))
    val p2 = low(ai, 12, 15).or(high(c, 3, 4)).mul(load(x, at + 64))
    val p3 = low(ci, 2, 63).mul(load(x, at + 96))
    val p4 = low(ci, 8, 63).mul(load(x, at + 128))
    val p5 = low(ci, 14, 3).or(high(e, 15, 2)).mul(load(x, at + 160))
    val p6 = low(ei, 4, 63).mul(load(x, at + 192))
    val p7 = low(ei, 10, 63).mul(load(x, at + 224))
    val first = p0.add(p1).add(p2.add(p3))
    first.add(p4.add(p5).add(p6.add(p7))).add(load(x, Offsets + at / 8)).reinterpretAsInts()

  inline def levels6(w: MemorySegment, x: MemorySegment): IntVector =
    val a = eight(w, 0, x, 0)
    val c = eight(w, 96, x, 256)
    lower(a).add(lower(c)).mul(scaleBytes(w, 192)).add(upper(a).add(upper(c)).mul(scaleBytes(w, 200)))

  // Dense inputs with a group size of 256 have one scale across all eight groups. The
  // integer sums of a block stay in their lanes: one conversion and one FMA per block
  // (two of each for 4-bit weights, whose minimums need their own), and one reduction per row.
  inline def block4(weights: MemorySegment, at: Long, input: MemorySegment, from: Long, acc: FloatVector): FloatVector =
    val w = weights.asSlice(at, Q4Bytes)
    val x = input.asSlice(from, Bytes)
    accumulate4(x, levels4(w, x), scaleBytes(w, 136), half(w, 144), half(w, 146), acc)

  inline def block6(weights: MemorySegment, at: Long, input: MemorySegment, from: Long, acc: FloatVector): FloatVector =
    val w = weights.asSlice(at, Q6Bytes)
    val x = input.asSlice(from, Bytes)
    MulAddLanes(floating(levels6(w, x)), FloatVector.broadcast(floats, half(w, 208) * x.get(f32, Scales)), acc)

  def part4(s: MemorySegment, b: Long): Float =
    // C2 can check the bounds of these two slices before any SIMD product at a constant
    // offset.
    val w = s.asSlice(b, Q4Bytes)
    val x = data.asSlice(0, Bytes)
    val m = floating(minimum4(w, x)).mul(-half(w, 146))
    val q = MulAddLanes(floating(levels4(w, x)), FloatVector.broadcast(floats, half(w, 144)), m)
    q.mul(FloatVector.fromMemorySegment(floats, x, Scales, LITTLE_ENDIAN)).reduceLanes(Op.ADD)

  def part6(s: MemorySegment, b: Long): Float =
    val w = s.asSlice(b, Q6Bytes)
    val x = data.asSlice(0, Bytes)
    val q = floating(levels6(w, x)).mul(half(w, 208))
    q.mul(FloatVector.fromMemorySegment(floats, x, Scales, LITTLE_ENDIAN)).reduceLanes(Op.ADD)

private object LaneBlock:
  // The 256 transposed shorts come first, then eight sums, eight scales and two vectors
  // of corrections.
  inline val Sums = 512
  inline val Scales = 544
  inline val Offsets = 576
  inline val Bytes = 640
  val i16 = ExpertPacking.i16
  val i32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  val f32 = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  val shorts = ShortVector.SPECIES_256
  val ints = IntVector.SPECIES_256
  val floats = FloatVector.SPECIES_256
  inline def load(s: MemorySegment, b: Int): ShortVector = ShortVector.fromMemorySegment(shorts, s, b.toLong, LITTLE_ENDIAN)
  inline def low(v: IntVector, inline shift: Int, inline mask: Int): ShortVector =
    v.lanewise(Op.LSHR, shift).reinterpretAsShorts().and(mask.toShort)
  inline def high(v: ShortVector, inline mask: Int, inline shift: Int): ShortVector =
    v.and(mask.toShort).reinterpretAsInts().lanewise(Op.LSHL, shift).reinterpretAsShorts()
  /** One fixed reduction tree, whatever vector width HotSpot compiles it for. */
  inline def total(v: FloatVector): Float =
    ((v.lane(0) + v.lane(4)) + (v.lane(1) + v.lane(5))) + ((v.lane(2) + v.lane(6)) + (v.lane(3) + v.lane(7)))
  inline def lower(v: IntVector): IntVector = v.lanewise(Op.LSHL, 16).lanewise(Op.ASHR, 16)
  inline def upper(v: IntVector): IntVector = v.lanewise(Op.ASHR, 16)
  inline def floating(v: IntVector): FloatVector = v.convertShape(Op.I2F, floats, 0).reinterpretAsFloats()
  inline def half(s: MemorySegment, b: Int): Float = java.lang.Float.float16ToFloat(s.get(i16, b.toLong))
  inline def scaleBytes(s: MemorySegment, b: Int): IntVector =
    ByteVector.fromMemorySegment(ByteVector.SPECIES_64, s, b.toLong, LITTLE_ENDIAN).convertShape(Op.B2I, ints, 0).reinterpretAsInts()

  inline def scaled4(scales: IntVector, products: ShortVector): IntVector =
    val p = products.reinterpretAsInts()
    lower(p).add(upper(p)).mul(scales)

  inline def minimum4(w: MemorySegment, x: MemorySegment): IntVector = scaleBytes(w, 136).mul(sums(x))

  inline def sums(x: MemorySegment): IntVector = IntVector.fromMemorySegment(ints, x, Sums, LITTLE_ENDIAN)

  /** `d` and `dmin` are the block's two factors. `minimums` are its eight scaled
    * minimums. These values come from the weights alone, so a caller with several inputs
    * reads them once.
    */
  inline def accumulate4(x: MemorySegment, levels: IntVector, minimums: IntVector, d: Float, dmin: Float, acc: FloatVector): FloatVector =
    val scale = x.get(f32, Scales)
    val q = MulAddLanes(floating(levels), FloatVector.broadcast(floats, d * scale), acc)
    MulAddLanes(floating(minimums.mul(sums(x))), FloatVector.broadcast(floats, -dmin * scale), q)
