package scallama.cpu

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{LongVector, VectorOperators as Op}
import scallama.loop
import scallama.gguf.{Codebook, Dequant, GgmlType, TensorInfo}

/** Decodes rows of the codebook formats IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S for
  * one worker. The reference decoders are in `gguf/Dequant.scala`. This decoder looks up eight
  * weights at a time as the bytes of a word and writes a whole row of them. It scales them in
  * vectors only after that, because a vector read back immediately after the words it is made
  * of would wait for them.
  */
private[cpu] final class CodebookBlocks(width: Int):
  import CodebookBlocks.*
  import ExpertRows.{floats, lanes}
  private val levels = new Array[Long](width / 8)
  private val scales = new Array[Float](width / 16)

  /** Decodes row `row` of a tensor whose rows have `cols` weights into `out`. */
  def read(t: TensorInfo, row: Long, cols: Int, out: Array[Float]): Unit =
    val (s, base, blocks) = (t.data, t.tpe.byteSize(row * cols), cols / 256)
    t.tpe match
      case GgmlType.IQ2_XXS => iq2Xxs(s, base, blocks)
      case GgmlType.IQ2_XS  => iq2Xs(s, base, blocks)
      case GgmlType.IQ2_S   => iq2S(s, base, blocks)
      case GgmlType.IQ3_XXS => iq3Xxs(s, base, blocks)
      case GgmlType.IQ3_S   => iq3S(s, base, blocks)
      case GgmlType.IQ1_M   => iq1M(s, base, blocks)
      case other => throw IllegalArgumentException(s"$other is not a codebook format")
    scaled(cols, out)

  private def scaled(cols: Int, out: Array[Float]): Unit =
    loop(cols / 16) { k =>
      val v = LongVector.fromArray(LongVector.SPECIES_128, levels, 2 * k).reinterpretAsBytes()
      loop(16 / lanes)(i => v.convertShape(Op.B2F, floats, i).reinterpretAsFloats().mul(scales(k)).intoArray(out, 16 * k + i * lanes))
    }

  /** The two scales of group `at` of 32 weights in the row. */
  private inline def scale(at: Int, first: Float, second: Float): Unit =
    scales(2 * at) = first
    scales(2 * at + 1) = second

  private inline def groups(blocks: Int, size: Long, base: Long)(inline visit: (Long, Int, Int) => Unit): Unit =
    loop(blocks)(block => loop(8)(g => visit(base + size * block, g, 8 * block + g)))

  private def iq2Xxs(s: MemorySegment, base: Long, blocks: Int): Unit =
    groups(blocks, 66, base) { (b, g, at) =>
      val words = s.get(I64, b + 2 + 8 * g)
      val d = Dequant.half(s)(b) * (0.5f + (words >>> 60).toInt) * 0.25f
      scale(at, d, d)
      loop(4)(l => levels(4 * at + l) = signed(Codebook.IQ2_XXS((words >>> (8 * l)).toInt & 255), sevens((words >>> (32 + 7 * l)).toInt & 127)))
    }

  private def iq2Xs(s: MemorySegment, base: Long, blocks: Int): Unit =
    groups(blocks, 74, base) { (b, g, at) =>
      val words = s.get(I64, b + 2 + 8 * g)
      twoScales(Dequant.half(s)(b), u8(s, b + 66 + g), at)
      loop(4) { l =>
        val word = (words >>> (16 * l)).toInt
        levels(4 * at + l) = signed(Codebook.IQ2_XS(word & 511), sevens((word >>> 9) & 127))
      }
    }

  private def iq2S(s: MemorySegment, base: Long, blocks: Int): Unit =
    groups(blocks, 82, base) { (b, g, at) =>
      val (low, high, signs) = (s.get(I32, b + 2 + 4 * g), u8(s, b + 66 + g), s.get(I32, b + 34 + 4 * g))
      twoScales(Dequant.half(s)(b), u8(s, b + 74 + g), at)
      loop(4) { l =>
        val point = ((low >>> (8 * l)) & 255) | (((high >>> (2 * l)) & 3) << 8)
        levels(4 * at + l) = signed(Codebook.IQ2_S(point), eights((signs >>> (8 * l)) & 255))
      }
    }

  private def twoScales(d: Float, both: Int, at: Int): Unit =
    scale(at, d * (0.5f + (both & 15)) * 0.25f, d * (0.5f + (both >>> 4)) * 0.25f)

  private def iq3Xxs(s: MemorySegment, base: Long, blocks: Int): Unit =
    groups(blocks, 98, base) { (b, g, at) =>
      val (low, signs) = (s.get(I64, b + 2 + 8 * g), s.get(I32, b + 66 + 4 * g))
      val d = Dequant.half(s)(b) * (0.5f + (signs >>> 28)) * 0.5f
      scale(at, d, d)
      loop(4) { l =>
        val two = (low >>> (16 * l)).toInt
        levels(4 * at + l) = signed(pair(Codebook.IQ3_XXS(two & 255), Codebook.IQ3_XXS((two >>> 8) & 255)), sevens((signs >>> (7 * l)) & 127))
      }
    }

  private def iq3S(s: MemorySegment, base: Long, blocks: Int): Unit =
    groups(blocks, 110, base) { (b, g, at) =>
      val (low, high, signs) = (s.get(I64, b + 2 + 8 * g), u8(s, b + 66 + g), s.get(I32, b + 74 + 4 * g))
      val d = Dequant.half(s)(b) * (2 * ((u8(s, b + 106 + g / 2) >>> (4 * (g % 2))) & 15) + 1)
      scale(at, d, d)
      loop(4) { l =>
        val (two, ninth) = ((low >>> (16 * l)).toInt, high >>> (2 * l))
        val first  = odd((two & 255) | ((ninth & 1) << 8))
        val second = odd(((two >>> 8) & 255) | ((ninth & 2) << 7))
        levels(4 * at + l) = signed(pair(first, second), eights((signs >>> (8 * l)) & 255))
      }
    }

  private def iq1M(s: MemorySegment, base: Long, blocks: Int): Unit =
    loop(blocks) { block =>
      val b = base + 56 * block
      val d = Dequant.scaleOf1M(s, b) * 0.125f
      loop(8) { g =>
        val (low, high) = (s.get(I32, b + 4 * g), s.get(I16, b + 32 + 2 * g))
        val both = s.get(I16, b + 48 + 2 * (g / 2)) >>> (6 * (g % 2))
        scale(8 * block + g, d * (2 * (both & 7) + 1), d * (2 * ((both >>> 3) & 7) + 1))
        loop(4)(l => levels(4 * (8 * block + g) + l) = eighths(((low >>> (8 * l)) & 255) | ((high >>> (4 * l)) & 15) << 8))
      }
    }

private[cpu] object CodebookBlocks:
  private val I16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private val I32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(LITTLE_ENDIAN)
  private val I64 = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(LITTLE_ENDIAN)

  def reads(tpe: GgmlType): Boolean = tpe match
    case GgmlType.IQ1_M | GgmlType.IQ2_XXS | GgmlType.IQ2_XS | GgmlType.IQ2_S | GgmlType.IQ3_XXS | GgmlType.IQ3_S => true
    case _ => false

  private inline def u8(s: MemorySegment, at: Long): Int = s.get(ValueLayout.JAVA_BYTE, at) & 0xff
  private inline def pair(first: Int, second: Int): Long = (first & 0xffffffffL) | (second.toLong << 32)

  /** For eight sign bits, a word whose byte `j` is all ones where bit `j` is set. */
  private val eights: Array[Long] = Array.tabulate(256)(bits => (0 until 8).map(j => if ((bits >>> j) & 1) == 1 then 0xffL << (8 * j) else 0L).sum)
  /** The same for the formats that store seven of eight sign bits: the eighth bit makes the
    * number of set bits even.
    */
  private val sevens: Array[Long] = Array.tabulate(128)(bits => eights(bits | ((Integer.bitCount(bits) & 1) << 7)))
  /** The points of IQ3_S with a byte for each magnitude. */
  private val odd: Array[Int] = Array.tabulate(512)(p => (0 until 4).map(j => (2 * ((Codebook.IQ3_S(p) >>> (3 * j)) & 7) + 1) << (8 * j)).sum)

  /** The points of IQ1_M in eighths, as a signed byte for each weight. Each weight moves up by
    * one eighth in the first 2,048 points and down by one eighth in the others.
    */
  private val eighths: Array[Long] = Array.tabulate(4096) { p =>
    val (point, move) = (Codebook.IQ1_M(p & 2047), if p < 2048 then 1 else -1)
    (0 until 8).map(j => ((8 * (((point >>> (2 * j)) & 3) - 1) + move) & 0xffL) << (8 * j)).sum
  }

  /** Eight magnitudes; the ones whose bit is set in `negative` change their sign. None is
    * zero, so no byte carries into the next.
    */
  private inline def signed(magnitudes: Long, negative: Long): Long =
    (magnitudes ^ negative) + (negative & 0x0101010101010101L)
