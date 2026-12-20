package scallama.cpu

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{ByteVector, IntVector, VectorOperators as Op}
import scala.annotation.tailrec
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.{loop, MulAdd}

/** The packed codes of an activation with a scale for each block of 256 and an
  * integer sum per group of 32 for Q4_K's minimum correction.
  */
private[cpu] final class DenseQ8(cols: Int):
  val codes = new Array[Int](cols)
  val scales = new Array[Float](cols / 256)
  val sums = new Array[Int](cols / 32)
  def pack(x: Array[Float], at: Int): Unit =
    QuantizedInput.pack(x, at, cols, 256)((b, d) => scales(b) = d, (i, q) => codes(i) = q,
      (g, sum) => if (g & 1) == 0 then sums(g / 2) = sum else sums(g / 2) += sum)

/** One worker owns the decoded integer block. Multiplying the codes by their
  * sub-block scales once leaves contiguous integer dots for every activation.
  * Even Q6's largest entire block sum fits Int (256 * 32 * 128 * 127).
  */
private[cpu] final class DenseInteger:
  import DenseInteger.*
  private val weights = new Array[Int](256)
  private val minima = new Array[Int](8)
  private val result = new Array[Float](DenseDots.Rows)

  private def dot(x: Array[Int], at: Int): Int =
    @tailrec def add(i: Int, acc: IntVector): Int =
      if i == 256 then acc.reduceLanes(Op.ADD)
      else add(i + lanes, acc.add(IntVector.fromArray(ints, weights, i).mul(IntVector.fromArray(ints, x, at + i))))
    add(0, IntVector.zero(ints))

  private def four(s: MemorySegment, b: Long): Unit =
    loop(4) { j =>
      val lo = Dequant.scaleK4(s, b + 4, 2 * j)
      val hi = Dequant.scaleK4(s, b + 4, 2 * j + 1)
      minima(2 * j) = Dequant.minK4(s, b + 4, 2 * j)
      minima(2 * j + 1) = Dequant.minK4(s, b + 4, 2 * j + 1)
      loop(0, 32, lanes) { k =>
        val v = load(s, b + 16 + j * 32 + k)
        store(v.and(15.toByte), lo, j * 64 + k)
        store(v.lanewise(Op.LSHR, 4), hi, j * 64 + 32 + k)
      }
    }

  private inline def store(v: ByteVector, scale: Int, at: Int): Unit =
    v.convertShape(Op.B2I, ints, 0).reinterpretAsInts().mul(scale).intoArray(weights, at)

  private def six(s: MemorySegment, b: Long): Unit =
    loop(2) { side =>
      loop(0, 32, lanes) { k =>
        val a = load(s, b + side * 64 + k)
        val c = load(s, b + side * 64 + 32 + k)
        val h = load(s, b + 128 + side * 32 + k)
        inline def group(inline j: Int, low: ByteVector, inline shift: Int): Unit =
          val codes = low.or(h.lanewise(Op.LSHR, shift).and(3.toByte).lanewise(Op.LSHL, 4)).sub(32.toByte)
          val scale = s.get(ValueLayout.JAVA_BYTE, b + 192 + side * 8 + j * 2 + k / 16)
          store(codes, scale.toInt, side * 128 + j * 32 + k)
        group(0, a.and(15.toByte), 0)
        group(1, c.and(15.toByte), 2)
        group(2, a.lanewise(Op.LSHR, 4), 4)
        group(3, c.lanewise(Op.LSHR, 4), 6)
      }
    }

  def apply(t: TensorInfo, row: Int, inputs: Array[DenseQ8], start: Int, n: Int, out: Array[Float]): Unit =
    val blocks = t.cols / 256
    val base = row.toLong * blocks * t.tpe.blockBytes
    java.util.Arrays.fill(result, 0, n, 0f)
    loop(blocks) { block =>
      val b = base + block.toLong * t.tpe.blockBytes
      if t.tpe == GgmlType.Q4_K then
        four(t.data, b)
        val d = half(t.data, b)
        val m = half(t.data, b + 2)
        loop(n) { i =>
          val x = inputs(i)
          val offset = IntVector.fromArray(IntVector.SPECIES_256, minima, 0)
            .mul(IntVector.fromArray(IntVector.SPECIES_256, x.sums, block * 8)).reduceLanes(Op.ADD)
          val scale = x.scales(block)
          result(i) = MulAdd(-m * scale, offset.toFloat, MulAdd(d * scale, dot(x.codes, block * 256).toFloat, result(i)))
        }
      else
        six(t.data, b)
        val d = half(t.data, b + 208)
        loop(n) { i =>
          val x = inputs(i)
          result(i) = MulAdd(d * x.scales(block), dot(x.codes, block * 256).toFloat, result(i))
        }
    }
    loop(n)(i => out((start + i) * t.rows + row) = result(i))

private object DenseInteger:
  private val ints = if IntVector.SPECIES_PREFERRED.length() >= 16 then IntVector.SPECIES_512 else IntVector.SPECIES_256
  private val lanes = ints.length()
  private val bytes = if lanes == 16 then ByteVector.SPECIES_128 else ByteVector.SPECIES_64
  private val i16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private inline def half(s: MemorySegment, at: Long) = java.lang.Float.float16ToFloat(s.get(i16, at))
  private inline def load(s: MemorySegment, at: Long) = ByteVector.fromMemorySegment(bytes, s, at, LITTLE_ENDIAN)
