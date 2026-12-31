package scallama.cpu

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{ByteVector, VectorOperators as Op}
import scallama.loop
import scallama.gguf.{Dequant, GgmlType, TensorInfo}

/** Decodes rows of Q2_K and Q3_K. Sixteen bytes hold two bits each of four runs of sixteen
  * weights, and every run has a scale of its own. The reference decoders are in
  * `gguf/Dequant.scala`.
  */
private[cpu] object LowBlocks:
  import ExpertRows.{floats, lanes}
  private val bytes = ByteVector.SPECIES_128

  def reads(tpe: GgmlType): Boolean = tpe == GgmlType.Q2_K || tpe == GgmlType.Q3_K

  /** Row `row` of a tensor whose rows have `cols` weights, into `out`. */
  def read(t: TensorInfo, row: Long, cols: Int, out: Array[Float]): Unit =
    val base = t.tpe.byteSize(row * cols)
    loop(cols / 256) { block =>
      val at = base + block.toLong * t.tpe.blockBytes
      loop(4)(part => if t.tpe == GgmlType.Q2_K then two(t.data, at, part, out, 256 * block) else three(t.data, at, part, out, 256 * block))
    }

  /** The number of the run that has bits 2 `g` and up of the bytes of `part`. */
  private inline def runOf(part: Int, inline g: Int): Int = 8 * (part / 2) + 2 * g + part % 2

  // block_q2_K: u8 scales[16], a scale and a minimum of four bits each; u8 qs[64]; half d, dmin
  private def two(s: MemorySegment, b: Long, part: Int, out: Array[Float], to: Int): Unit =
    val codes = sixteen(s, b + 16 + 16 * part)
    val (d, least) = (Dequant.half(s)(b + 80), Dequant.half(s)(b + 82))
    inline def run(inline g: Int): Unit =
      val i = runOf(part, g)
      val both = u8(s, b + i)
      write(codes.lanewise(Op.LSHR, 2 * g).and(3.toByte), d * (both & 15), least * (both >>> 4), out, to + 16 * i)
    run(0)
    run(1)
    run(2)
    run(3)

  // block_q3_K: u8 hmask[32], one high bit for each of eight groups; u8 qs[64]; u8 scales[12]; half d.
  // A clear high bit subtracts four from the two low bits.
  private def three(s: MemorySegment, b: Long, part: Int, out: Array[Float], to: Int): Unit =
    val low  = sixteen(s, b + 32 + 16 * part)
    val high = sixteen(s, b + 16 * (part % 2)).lanewise(Op.LSHR, 4 * (part / 2))
    val d = Dequant.half(s)(b + 108)
    inline def run(inline g: Int): Unit =
      val i = runOf(part, g)
      val six = ((u8(s, b + 96 + i % 8) >>> (4 * (i / 8))) & 15) + 16 * ((u8(s, b + 104 + i % 4) >>> (2 * (i / 4))) & 3)
      val third = high.lanewise(Op.LSHR, g).and(1.toByte).lanewise(Op.LSHL, 2)
      write(low.lanewise(Op.LSHR, 2 * g).and(3.toByte).add(third).sub(4.toByte), d * (six - 32), 0f, out, to + 16 * i)
    run(0)
    run(1)
    run(2)
    run(3)

  private def write(levels: ByteVector, scale: Float, least: Float, out: Array[Float], to: Int): Unit =
    loop(16 / lanes)(i => levels.convertShape(Op.B2F, floats, i).reinterpretAsFloats().mul(scale).sub(least).intoArray(out, to + i * lanes))

  private def sixteen(s: MemorySegment, at: Long): ByteVector = ByteVector.fromMemorySegment(bytes, s, at, LITTLE_ENDIAN)
  private def u8(s: MemorySegment, at: Long): Int = s.get(ValueLayout.JAVA_BYTE, at) & 255
