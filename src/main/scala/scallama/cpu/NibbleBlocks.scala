package scallama.cpu

import java.lang.foreign.MemorySegment
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{ByteVector, FloatVector, VectorOperators as Op}
import scallama.loop
import scallama.gguf.{Dequant, GgmlType, TensorInfo}

/** Decodes rows of the four-bit formats whose codes pick one of sixteen levels from a table:
  * IQ4_NL, IQ4_XS and NVFP4. MXFP4, which also has an integer form, is in `MxBlock`. Sixteen
  * bytes of codes are looked up at a time.
  */
private[cpu] object NibbleBlocks:
  import ExpertRows.{floats, lanes}
  private val bytes  = ByteVector.SPECIES_128
  private val uneven = ByteVector.fromArray(bytes, Dequant.UnevenLevels, 0)
  // Twice the levels, which are then whole numbers, and half of every scale.
  private val doubled = ByteVector.fromArray(bytes, Array[Byte](0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12), 0)
  // A run of NVFP4 weights with one scale and in one nibble is eight long.
  private val halves = if lanes > 8 then FloatVector.SPECIES_256 else floats

  def reads(tpe: GgmlType): Boolean = tpe == GgmlType.IQ4_NL || tpe == GgmlType.IQ4_XS || tpe == GgmlType.NVFP4

  /** Row `row` of a tensor whose rows have `cols` weights, into `out`. */
  def read(t: TensorInfo, row: Long, cols: Int, out: Array[Float]): Unit =
    val base = t.tpe.byteSize(row * cols)
    t.tpe match
      case GgmlType.IQ4_NL =>
        loop(cols / 32) { k =>
          val b = base + 18L * k
          group(t.data, b + 2, Dequant.half(t.data)(b), out, 32 * k)
        }
      case GgmlType.IQ4_XS =>
        loop(cols / 256) { block =>
          val b = base + 136L * block
          loop(8)(g => group(t.data, b + 8 + 16 * g, Dequant.scaleXs(t.data, b, g), out, 256 * block + 32 * g))
        }
      case GgmlType.NVFP4 =>
        val factor = 0.5f * t.factor(row * cols)
        loop(cols / 32) { k =>
          val b      = base + 36L * (k / 2)
          val first  = 2 * (k % 2)
          val packed = codes(t.data, b + 4 + 8 * first)
          val low    = packed.and(15.toByte).selectFrom(doubled)
          val high   = packed.lanewise(Op.LSHR, 4).selectFrom(doubled)
          // Each sixteen weights with a scale are the low nibbles of eight bytes and then the high ones.
          inline def sixteen(inline run: Int): Unit =
            val scale = factor * Dequant.scaleNv(t.data, b + first + run)
            writeHalf(low, run, scale, out, 32 * k + 16 * run)
            writeHalf(high, run, scale, out, 32 * k + 16 * run + 8)
          sixteen(0)
          sixteen(1)
        }
      case other => throw IllegalArgumentException(s"$other is not a table of sixteen levels")

  private def codes(s: MemorySegment, at: Long): ByteVector = ByteVector.fromMemorySegment(bytes, s, at, LITTLE_ENDIAN)

  /** 32 weights with one scale, the first sixteen in the low nibbles. */
  private def group(s: MemorySegment, at: Long, scale: Float, out: Array[Float], to: Int): Unit =
    val packed = codes(s, at)
    write(packed.and(15.toByte).selectFrom(uneven), scale, out, to)
    write(packed.lanewise(Op.LSHR, 4).selectFrom(uneven), scale, out, to + 16)

  /** Eight weights: the first or the second half of `levels`. Which part of a vector is widened
    * is a constant where this is used, because the compiler needs it to make one instruction of it.
    */
  private inline def writeHalf(levels: ByteVector, inline half: Int, scale: Float, out: Array[Float], to: Int): Unit =
    if halves.length() == 8 then widened(levels, half, scale).intoArray(out, to)
    else
      widened(levels, 2 * half, scale).intoArray(out, to)
      widened(levels, 2 * half + 1, scale).intoArray(out, to + 4)
  private inline def widened(levels: ByteVector, inline part: Int, scale: Float) =
    levels.convertShape(Op.B2F, halves, part).reinterpretAsFloats().mul(scale)

  private def write(levels: ByteVector, scale: Float, out: Array[Float], to: Int): Unit =
    loop(16 / lanes)(i => levels.convertShape(Op.B2F, floats, i).reinterpretAsFloats().mul(scale).intoArray(out, to + i * lanes))
