package scallama.cpu

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{ByteVector, FloatVector, VectorOperators as Op}
import scallama.backend.CpuBackend
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.{loop, MulAddLanes}

/** One expanded weight row for each worker. The packed row is read once no matter how
  * many input rows chose it. Even the scalar decoder needs only this much space.
  */
private[cpu] final class ExpertRows(width: Int, vectorized: Boolean, fixedReduction: Boolean = false):
  import ExpertRows.*
  private val weights = new Array[Float](width)
  private val halves = new Array[Short](width)
  private val laneSums = new Array[Float](lanes)
  private val levels = new Array[Byte](256)
  private lazy val codebook = CodebookBlocks(width)
  private val simd = vectorized && (lanes == 8 || lanes == 16 || lanes == 4)

  private def finish(v: FloatVector): Float =
    if fixedReduction then total(v) else
      v.intoArray(laneSums, 0)
      laneSum()

  def read(t: TensorInfo, row: Long, cols: Int): Unit =
    val start = row * cols
    val offset = t.tpe.byteSize(start)
    if simd then t.tpe match
      case GgmlType.Q4_K => q4(t.data, offset, cols)((i, v) => v.intoArray(weights, i))
      case GgmlType.Q6_K => q6(t.data, offset, cols)((i, v) => v.intoArray(weights, i))
      case GgmlType.Q5_K => five(t.data, offset, cols)
      case GgmlType.MXFP4 => MxBlock.floats(t.data, offset, cols)((i, v) => v.intoArray(weights, i))
      case tpe if NibbleBlocks.reads(tpe) => NibbleBlocks.read(t, row, cols, weights)
      case tpe if CodebookBlocks.reads(tpe) => codebook.read(t, row, cols, weights)
      case tpe if LowBlocks.reads(tpe) => LowBlocks.read(t, row, cols, weights)
      case GgmlType.Q8_0 => q8(t.data, offset, cols)((i, v) => v.intoArray(weights, i))
      case GgmlType.F16  => f16(t.data, offset, cols)
      case _ => Dequant.range(t, start, cols, weights, 0, levels)
    else Dequant.range(t, start, cols, weights, 0, levels)

  private inline def six(low: ByteVector, high: ByteVector, inline shift: Int, scale: Float): FloatVector =
    val hi = high.lanewise(Op.LSHR, shift).and(3.toByte).lanewise(Op.LSHL, 4)
    widen(low.or(hi).sub(32.toByte)).mul(scale)

  def single(t: TensorInfo, row: Long, cols: Int, x: Array[Float], at: Int): Float =
    val b = t.tpe.byteSize(row * cols)
    // The K decoders visit interleaved columns. A single-row call needs the shared row's column order.
    if simd && fixedReduction && t.tpe == GgmlType.Q4_K then dot4(t.data, b, cols, x, at)
    else if simd && fixedReduction && t.tpe == GgmlType.Q6_K then dot6(t.data, b, cols, x, at)
    else if simd && t.tpe == GgmlType.MXFP4 then
      var acc = FloatVector.zero(floats)
      MxBlock.floats(t.data, b, cols)((i, v) => acc = MulAddLanes(v, FloatVector.fromArray(floats, x, at + i), acc))
      finish(acc)
    else if simd && t.tpe == GgmlType.Q8_0 then dot8(t.data, b, cols, x, at)
    else
      read(t, row, cols)
      dot(x, at, cols)

  def fuses(t: TensorInfo): Boolean = simd && (t.tpe == GgmlType.Q4_K || t.tpe == GgmlType.Q6_K || t.tpe == GgmlType.Q8_0)

  private[cpu] inline def vectors(inline bits: Int, t: TensorInfo, row: Int)(inline use: (Int, FloatVector) => Unit): Unit =
    val cols = t.cols
    val base = t.tpe.byteSize(row.toLong * cols)
    inline if bits == 4 then q4(t.data, base, cols)(use)
    else inline if bits == 6 then q6(t.data, base, cols)(use)
    else q8(t.data, base, cols)(use)

  private def dot4(s: MemorySegment, b: Long, cols: Int, x: Array[Float], at: Int): Float =
    var sum = FloatVector.zero(floats)
    q4(s, b, cols)((i, v) => sum = MulAddLanes(v, FloatVector.fromArray(floats, x, at + i), sum))
    finish(sum)

  private def dot6(s: MemorySegment, b: Long, cols: Int, x: Array[Float], at: Int): Float =
    var sum = FloatVector.zero(floats)
    q6(s, b, cols)((i, v) => sum = MulAddLanes(v, FloatVector.fromArray(floats, x, at + i), sum))
    finish(sum)

  private def dot8(s: MemorySegment, b: Long, cols: Int, x: Array[Float], at: Int): Float =
    var sum = FloatVector.zero(floats)
    q8(s, b, cols)((i, v) => sum = MulAddLanes(v, FloatVector.fromArray(floats, x, at + i), sum))
    finish(sum)

  def dot(x: Array[Float], at: Int, cols: Int): Float =
    if simd then vectorDot(x, at, cols) else CpuBackend.dot(weights, 0, x, at, cols)

  private def vectorDot(x: Array[Float], at: Int, cols: Int): Float =
    val end = floats.loopBound(cols)
    var acc = FloatVector.zero(floats)
    loop(0, end, lanes) { col =>
      acc = MulAddLanes(FloatVector.fromArray(floats, weights, col), FloatVector.fromArray(floats, x, at + col), acc)
    }
    var sum = finish(acc)
    loop(end, cols, 1)(i => sum += weights(i) * x(at + i))
    sum

  private def laneSum(): Float =
    var sum = 0f
    loop(lanes)(i => sum += laneSums(i))
    sum

  private inline def q4(s: MemorySegment, base: Long, cols: Int)(inline use: (Int, FloatVector) => Unit): Unit =
    loop(cols / 256) { block =>
      val b = base + 144L * block
      Dequant.groupsK4(s, Dequant.half(s)(b), Dequant.half(s)(b + 2), b + 4) { (group, d0, m0, d1, m1) =>
        loop(0, 32, lanes) { i =>
          val packed = bytesAt(s, b + 16 + group * 32 + i)
          val col = block * 256 + group * 64 + i
          use(col, widen(packed.and(15.toByte)).mul(d0).sub(m0))
          use(col + 32, widen(packed.lanewise(Op.LSHR, 4)).mul(d1).sub(m1))
        }
      }
    }

  // A method of its own: `read` contains the loops for the other formats, and HotSpot
  // optimizes a method less well the longer it is.
  // The same as Q4_K, with a fifth bit for each weight in the 32 bytes before the nibbles:
  // one bit of every byte for each group of 32.
  private def five(s: MemorySegment, base: Long, cols: Int): Unit =
    loop(cols / 256) { block =>
      val b = base + 176L * block
      Dequant.groupsK4(s, Dequant.half(s)(b), Dequant.half(s)(b + 2), b + 4) { (group, d0, m0, d1, m1) =>
        loop(0, 32, lanes) { i =>
          val packed = bytesAt(s, b + 48 + group * 32 + i)
          val fifth  = bytesAt(s, b + 16 + i).lanewise(Op.LSHR, 2 * group)
          val col = block * 256 + group * 64 + i
          widen(packed.and(15.toByte).or(fifth.and(1.toByte).lanewise(Op.LSHL, 4))).mul(d0).sub(m0).intoArray(weights, col)
          widen(packed.lanewise(Op.LSHR, 4).or(fifth.and(2.toByte).lanewise(Op.LSHL, 3))).mul(d1).sub(m1).intoArray(weights, col + 32)
        }
      }
    }

  private inline def q6(s: MemorySegment, base: Long, cols: Int)(inline use: (Int, FloatVector) => Unit): Unit =
    loop(cols / 256) { block =>
      val b = base + 210L * block
      val d = Dequant.half(s)(b + 208)
      loop(2) { side =>
        loop(0, 32, lanes) { i =>
          val a = bytesAt(s, b + side * 64 + i)
          val c = bytesAt(s, b + side * 64 + 32 + i)
          val h = bytesAt(s, b + 128 + side * 32 + i)
          val col = block * 256 + side * 128 + i
          val sc = b + 192 + side * 8 + i / 16
          use(col, six(a.and(15.toByte), h, 0, d * s.get(ValueLayout.JAVA_BYTE, sc)))
          use(col + 32, six(c.and(15.toByte), h, 2, d * s.get(ValueLayout.JAVA_BYTE, sc + 2)))
          use(col + 64, six(a.lanewise(Op.LSHR, 4), h, 4, d * s.get(ValueLayout.JAVA_BYTE, sc + 4)))
          use(col + 96, six(c.lanewise(Op.LSHR, 4), h, 6, d * s.get(ValueLayout.JAVA_BYTE, sc + 6)))
        }
      }
    }

  private inline def q8(s: MemorySegment, base: Long, cols: Int)(inline use: (Int, FloatVector) => Unit): Unit =
    import GgmlType.{Q8Bytes, Q8ScaleBytes, Q8Values}
    loop(cols / Q8Values) { block =>
      val b = base + block.toLong * Q8Bytes
      val d = Dequant.half(s)(b)
      loop(0, Q8Values, lanes)(i => use(block * Q8Values + i, widen(bytesAt(s, b + Q8ScaleBytes + i)).mul(d)))
    }

  // The Vector API converts shorts as integers. HotSpot turns this plain loop over arrays
  // into the processor's own half-to-float conversion (F16C), eight values at a time.
  private def f16(s: MemorySegment, base: Long, cols: Int): Unit =
    MemorySegment.copy(s, i16, base, halves, 0, cols)
    loop(cols)(i => weights(i) = java.lang.Float.float16ToFloat(halves(i)))

private[cpu] object ExpertRows:
  val floats = FloatVector.SPECIES_PREFERRED
  val lanes = floats.length()
  // Floating-point add reductions may regroup lanes when HotSpot compiles for a new row
  // width. Use the same tree for a decoded row, a fused multi-row product and a single row.
  def total(v: FloatVector): Float =
    inline def four(inline i: Int) = (v.lane(i) + v.lane(i + 1)) + (v.lane(i + 2) + v.lane(i + 3))
    if lanes == 4 then four(0)
    else if lanes == 8 then four(0) + four(4)
    else (four(0) + four(4)) + (four(8) + four(12))
  private val bytes = if lanes >= 16 then ByteVector.SPECIES_128 else ByteVector.SPECIES_64
  private val i16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private inline def bytesAt(s: MemorySegment, b: Long): ByteVector =
    if lanes == 4 then ByteVector.fromMemorySegment(bytes, s, b, LITTLE_ENDIAN, bytes.indexInRange(0, 4))
    else ByteVector.fromMemorySegment(bytes, s, b, LITTLE_ENDIAN)
  private inline def widen(v: ByteVector): FloatVector = v.convertShape(Op.B2F, floats, 0).reinterpretAsFloats()
