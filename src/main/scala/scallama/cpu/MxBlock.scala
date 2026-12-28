package scallama.cpu

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import jdk.incubator.vector.{ByteVector, FloatVector, ShortVector, VectorOperators as Op}
import scallama.{loop, MulAdd}
import scallama.gguf.TensorInfo

/** The sixteen low nibbles and the sixteen high nibbles share one exponent.
  * Twice each E2M1 level is an exact signed byte, including on a processor
  * without native four-bit floating-point arithmetic.
  */
private[cpu] object MxBlock:
  private val bytes = ByteVector.SPECIES_128
  private val lut = ByteVector.fromArray(bytes, Array[Byte](0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12), 0)
  private val scales = Array.tabulate(256)(e => if e == 255 then Float.NaN else Math.scalb(1f, e - 128))

  private inline def scale(s: MemorySegment, b: Long) = scales(s.get(ValueLayout.JAVA_BYTE, b) & 255)
  private inline def codes(s: MemorySegment, b: Long) = ByteVector.fromMemorySegment(bytes, s, b + 1, LITTLE_ENDIAN)
  private inline def low(p: ByteVector) = p.and(15.toByte).selectFrom(lut)
  private inline def high(p: ByteVector) = p.lanewise(Op.LSHR, 4).selectFrom(lut)

  inline def floats(s: MemorySegment, base: Long, cols: Int)(inline use: (Int, FloatVector) => Unit): Unit =
    import ExpertRows.{floats as lanes, lanes as width}
    loop(cols / 32) { block =>
      val b = base + block * 17L
      val p = codes(s, b)
      val d = scale(s, b)
      val lo = low(p)
      val hi = high(p)
      loop(16 / width)(i => use(block * 32 + i * width, lo.convertShape(Op.B2F, lanes, i).reinterpretAsFloats().mul(d)))
      loop(16 / width)(i => use(block * 32 + 16 + i * width, hi.convertShape(Op.B2F, lanes, i).reinterpretAsFloats().mul(d)))
    }

  final class Input(cols: Int, groupSize: Int) extends QuantizedInput:
    private val values = new Array[Short](cols)
    private val gains = new Array[Float](Math.ceilDiv(cols, groupSize))
    def pack(x: Array[Float], at: Int): Unit =
      QuantizedInput.pack(x, at, cols, groupSize)((g, d) => gains(g) = d, (i, q) => values(i) = q.toShort, (_, _) => ())

    def dot(tensor: TensorInfo, row: Long, worker: Int): Float =
      val species = ShortVector.SPECIES_256
      val blocks = cols / 32
      val base = row * blocks * 17L
      // Each lane sums two products, each bounded by 12*127. Widen the horizontal
      // sum, because the sum for the entire block can exceed the range of a short.
      var total = 0f
      loop(blocks) { i =>
        val b = base + i * 17L
        val p = codes(tensor.data, b)
        inline def products(v: ByteVector, at: Int) =
          v.convertShape(Op.B2S, species, 0).reinterpretAsShorts().mul(ShortVector.fromArray(species, values, at))
        val pairs = products(low(p), 32 * i).add(products(high(p), 32 * i + 16)).reinterpretAsInts()
        val sum = pairs.lanewise(Op.LSHL, 16).lanewise(Op.ASHR, 16).add(pairs.lanewise(Op.ASHR, 16)).reduceLanes(Op.ADD)
        val weight = scale(tensor.data, b)
        val gain = gains(32 * i / groupSize)
        val combined = weight * gain
        // The integer sum can rescue an underflowing scale, or be zero even if the scales overflow.
        total = if !combined.isFinite || (gain != 0f && Math.abs(combined) < java.lang.Float.MIN_NORMAL) then
          (weight.toDouble * gain * sum + total).toFloat
        else MulAdd(combined, sum.toFloat, total)
      }
      total
