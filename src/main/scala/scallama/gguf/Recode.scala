package scallama.gguf

import scallama.{argMax, loop}
import java.lang.Float.{float16ToFloat, floatToFloat16}
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.ByteOrder

/** Rewrites tensors in a format that a backend's kernels do not read into one they do, when
  * a model is loaded.
  *
  * Formats that store small integers times a scale per block (Q4_0, Q5_0, Q2_0, Q1_0, IQ4_NL)
  * become Q8_0, which holds the same numbers. So do IQ4_XS and IQ3_S. Their scale for every 32
  * weights has more bits than the float16 scale of Q8_0, and rounding it changes a weight by at
  * most one part in 2,048 of itself. Anything else becomes F32, which loses no accuracy.
  *
  * Both cost memory. Q8_0 takes about twice what four-bit weights take in the file and nearly
  * four times what two-bit weights take. F32 takes four bytes for every weight.
  */
object Recode:
  import GgmlType.{Q8Bytes, Q8ScaleBytes, Q8Values}
  private val halfLayout = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  // The same alignment for all rewritten tensors in host memory. Chosen, not measured.
  private inline val Alignment = 64L

  def storedType(tpe: GgmlType, readable: GgmlType => Boolean): GgmlType =
    if readable(tpe) then tpe
    else if (Dequant.Leveled(tpe) || Dequant.Grouped(tpe)) && readable(GgmlType.Q8_0) then GgmlType.Q8_0
    else GgmlType.F32

  /** Returns `t` unchanged if `readable`, otherwise in a readable format allocated from `arena`. */
  def apply(t: TensorInfo, readable: GgmlType => Boolean, arena: Arena): TensorInfo =
    val stored = storedType(t.tpe, readable)
    if stored == t.tpe then t
    else if stored != GgmlType.Q8_0 then float(t, arena)
    else if Dequant.Grouped(t.tpe) then eightBitGroups(t, arena)
    else eightBit(t, arena)

  private def float(t: TensorInfo, arena: Arena): TensorInfo =
    val values = Dequant.all(t)
    val data   = arena.allocate(values.length * 4L, Alignment)
    MemorySegment.copy(values, 0, data, ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN), 0, values.length)
    TensorInfo(t.name, t.shape, GgmlType.F32, data)

  /** Writes `values` times `factor` as Q8_0 blocks into `out` from its start, the way llama.cpp
    * quantizes.
    *
    * Each block of 32 takes its largest magnitude divided by 127, stored as float16, as its scale.
    * Every value is divided by that stored scale, rounded half away from zero and kept within
    * ±127. A value is off by at most half the stored scale plus 127 times the amount float16
    * rounded the scale by: 1/254 of the block's largest and 1/2048 of it again where the scale is
    * a normal float16, and more where it is smaller than float16's least normal number. A block
    * whose scale becomes zero or not finite as float16 is written as zeros; `values.length` is
    * whole blocks.
    */
  def eightBit(values: Array[Float], factor: Float, out: MemorySegment): Unit =
    require(values.length % Q8Values == 0 && out.byteSize() >= GgmlType.Q8_0.byteSize(values.length.toLong),
      "Q8_0 is written in whole blocks")
    eightBit(values, values.length, factor, out)

  /** Writes a whole number of blocks from a reusable buffer, including a short final tile. */
  private[scallama] def eightBit(values: Array[Float], count: Int, factor: Float, out: MemorySegment): Unit =
    loop(count / Q8Values) { block =>
      val from   = block * Q8Values
      val most   = Math.abs(values(from + argMax(Q8Values)(i => Math.abs(values(from + i) * factor))) * factor)
      val half   = floatToFloat16(most / Byte.MaxValue)
      val stored = float16ToFloat(half)
      val held   = stored != 0f && stored.isFinite
      val to     = block.toLong * Q8Bytes
      out.set(halfLayout, to, if held then half else 0.toShort)
      val inverse = if held then 1f / stored else 0f
      loop(Q8Values) { i =>
        val level = values(from + i) * factor * inverse
        out.set(ValueLayout.JAVA_BYTE, to + Q8ScaleBytes + i, quantized(level))
      }
    }

  private inline def quantized(level: Float): Byte =
    val rounded = Math.signum(level) * Math.floor(Math.abs(level) + 0.5)
    Math.max(-Byte.MaxValue.toDouble, Math.min(Byte.MaxValue.toDouble, rounded)).toByte

  /** Expand part of one Q5_0 matrix into the upload buffer. A transfer may split
    * a Q8_0 block, even between the two bytes of its original scale.
    *
    * @param from the matrix's byte offset in the source
    * @param offset where the requested bytes start in the expanded matrix
    */
  private[scallama] def q5ToQ8(source: MemorySegment, from: Long, offset: Long, dst: MemorySegment): Unit =
    val first = offset / Q8Bytes
    val end = Math.ceilDiv(offset + dst.byteSize(), Q8Bytes.toLong)
    val levels = new Array[Byte](Q8Values)
    loop(Math.toIntExact(end - first)) { i =>
      val block = first + i
      val in = from + block * GgmlType.Q5_0.blockBytes
      val out = block * Q8Bytes - offset
      val lo = (-out).max(0L)
      val hi = (dst.byteSize() - out).min(Q8Bytes.toLong)
      if lo < Q8ScaleBytes then
        MemorySegment.copy(source, in + lo, dst, out + lo, hi.min(Q8ScaleBytes.toLong) - lo)
      if hi > Q8ScaleBytes then
        Dequant.levels(GgmlType.Q5_0, source, in, levels)
        val start = lo.toInt.max(Q8ScaleBytes)
        MemorySegment.copy(levels, start - Q8ScaleBytes, dst, ValueLayout.JAVA_BYTE, out + start, hi.toInt - start)
    }

  /** Converts a tensor in a leveled format to Q8_0.
    *
    * A block of a leveled format holds its scale and its levels. It becomes one Q8_0 block for
    * every 32 weights in it, each with the same scale.
    */
  private def eightBit(t: TensorInfo, arena: Arena): TensorInfo =
    val (elems, bytes) = (t.tpe.blockElems, t.tpe.blockBytes)
    val blocks         = Math.toIntExact(t.elems / elems)
    val data           = arena.allocate(GgmlType.Q8_0.byteSize(t.elems), Alignment)
    val q              = new Array[Byte](elems)
    loop(blocks) { block =>
      val from = block.toLong * bytes
      Dequant.levels(t.tpe, t.data, from, q)
      loop(elems / Q8Values) { part =>
        val to = (block.toLong * (elems / Q8Values) + part) * Q8Bytes
        MemorySegment.copy(t.data, from, data, to, Q8ScaleBytes)
        MemorySegment.copy(q, part * Q8Values, data, ValueLayout.JAVA_BYTE, to + Q8ScaleBytes, Q8Values)
      }
    }
    t.copy(tpe = GgmlType.Q8_0, data = data)

  /** A group of 32 weights of a grouped format becomes a Q8_0 block with the nearest float16 to its scale. */
  private def eightBitGroups(t: TensorInfo, arena: Arena): TensorInfo =
    val groups = t.tpe.blockElems / Q8Values
    val data   = arena.allocate(GgmlType.Q8_0.byteSize(t.elems), Alignment)
    val q      = new Array[Byte](Q8Values)
    loop(Math.toIntExact(t.elems / t.tpe.blockElems)) { block =>
      loop(groups) { g =>
        val to     = (block.toLong * groups + g) * Q8Bytes
        val half   = floatToFloat16(Dequant.group(t.tpe, t.data, block.toLong * t.tpe.blockBytes, g, q))
        val stored = float16ToFloat(half)
        val held   = stored != 0f && stored.isFinite
        data.set(halfLayout, to, if held then half else 0.toShort)
        if held then MemorySegment.copy(q, 0, data, ValueLayout.JAVA_BYTE, to + Q8ScaleBytes, Q8Values)
        else loop(Q8Values)(i => data.set(ValueLayout.JAVA_BYTE, to + Q8ScaleBytes + i, 0.toByte))
      }
    }
    t.copy(tpe = GgmlType.Q8_0, data = data)
