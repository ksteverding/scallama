package scallama.gguf

import scallama.loop
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.ByteOrder

/** Tensors in a format that a backend's kernels do not read, written anew in one they do when
  * a model is loaded. The formats that are levels times a scale per block (Q4_0, Q5_0, Q2_0,
  * Q1_0, IQ4_NL) become Q8_0, which says the same numbers. So do those with a scale for every 32
  * weights that has more bits than Q8_0's float16 (IQ4_XS, IQ3_S): rounding it changes a weight
  * by at most one part in 2,048 of itself. Anything else becomes F32. That costs memory, up to
  * four times what the file takes for two-bit weights, and no accuracy.
  */
object Recode:
  private val halfLayout = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
  private val Q8Block = GgmlType.Q8_0.blockElems

  def storedType(tpe: GgmlType, readable: GgmlType => Boolean): GgmlType =
    if readable(tpe) then tpe
    else if (Dequant.Leveled(tpe) || Dequant.Grouped(tpe)) && readable(GgmlType.Q8_0) then GgmlType.Q8_0 else GgmlType.F32

  /** `t` as it is if `readable`, else in a readable format, in memory of `arena`. */
  def apply(t: TensorInfo, readable: GgmlType => Boolean, arena: Arena): TensorInfo =
    val stored = storedType(t.tpe, readable)
    if stored == t.tpe then t
    else if Dequant.Grouped(t.tpe) && stored == GgmlType.Q8_0 then eightBitGroups(t, arena)
    else if stored == GgmlType.Q8_0 then eightBit(t, arena)
    else
      val values = Dequant.all(t)
      val data   = arena.allocate(values.length * 4L, 64)
      MemorySegment.copy(values, 0, data, ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN), 0, values.length)
      TensorInfo(t.name, t.shape, GgmlType.F32, data)

  /** `values` times `factor` as Q8_0 blocks into `out` from its start, as llama.cpp quantizes:
    * each block of 32 is its largest magnitude over 127 as float16 holds it, and every value over
    * that stored scale, rounded half away from zero and kept within ±127. A value is off by at
    * most half the stored scale plus 127 times what float16 rounded the scale by: 1/254 of the
    * block's largest and 1/2048 of it again where the scale is a normal float16, more where it is
    * smaller than float16's least normal number. A block whose scale float16 cannot hold, zero or
    * not finite, is written as zeros; `values.length` is whole blocks.
    */
  def eightBit(values: Array[Float], factor: Float, out: MemorySegment): Unit =
    require(values.length % Q8Block == 0 && out.byteSize() >= GgmlType.Q8_0.byteSize(values.length.toLong), "Q8_0 is written in whole blocks")
    eightBit(values, values.length, factor, out)

  /** A whole number of blocks from a reusable buffer, including a short final tile. */
  private[scallama] def eightBit(values: Array[Float], count: Int, factor: Float, out: MemorySegment, offset: Long = 0L): Unit =
    loop(count / Q8Block) { block =>
      val from   = block * Q8Block
      val most   = Math.abs(values(from + scallama.argMax(Q8Block)(i => Math.abs(values(from + i) * factor))) * factor)
      val half   = java.lang.Float.floatToFloat16(most / 127f)
      val stored = java.lang.Float.float16ToFloat(half)
      val held   = stored != 0f && stored.isFinite
      val to     = offset + block.toLong * GgmlType.Q8_0.blockBytes
      out.set(halfLayout, to, if held then half else 0.toShort)
      val inverse = if held then 1f / stored else 0f
      loop(Q8Block) { i =>
        val level = values(from + i) * factor * inverse
        out.set(ValueLayout.JAVA_BYTE, to + 2 + i, Math.max(-127.0, Math.min(127.0, Math.signum(level) * Math.floor(Math.abs(level) + 0.5))).toByte)
      }
    }

  /** A block of a leveled format is its scale and levels: as many Q8_0 blocks as it has
    * times 32 weights, each with the same scale.
    */
  private def eightBit(t: TensorInfo, arena: Arena): TensorInfo =
    val (elems, bytes) = (t.tpe.blockElems, t.tpe.blockBytes)
    val blocks         = Math.toIntExact(t.elems / elems)
    val data           = arena.allocate(GgmlType.Q8_0.byteSize(t.elems), 64)
    val q              = new Array[Byte](elems)
    loop(blocks) { block =>
      val from = block.toLong * bytes
      Dequant.levels(t.tpe, t.data, from, q)
      loop(elems / Q8Block) { part =>
        val to = (block.toLong * (elems / Q8Block) + part) * GgmlType.Q8_0.blockBytes
        MemorySegment.copy(t.data, from, data, to, 2)
        MemorySegment.copy(q, part * Q8Block, data, ValueLayout.JAVA_BYTE, to + 2, Q8Block)
      }
    }
    t.copy(tpe = GgmlType.Q8_0, data = data)

  /** Every group of 32 weights of a grouped format is a Q8_0 block with the scale nearest to its own. */
  private def eightBitGroups(t: TensorInfo, arena: Arena): TensorInfo =
    val groups = t.tpe.blockElems / Q8Block
    val data   = arena.allocate(GgmlType.Q8_0.byteSize(t.elems), 64)
    val q      = new Array[Byte](Q8Block)
    loop(Math.toIntExact(t.elems / t.tpe.blockElems)) { block =>
      loop(groups) { g =>
        val to     = (block.toLong * groups + g) * GgmlType.Q8_0.blockBytes
        val half   = java.lang.Float.floatToFloat16(Dequant.group(t.tpe, t.data, block.toLong * t.tpe.blockBytes, g, q))
        val stored = java.lang.Float.float16ToFloat(half)
        val held   = stored != 0f && stored.isFinite
        data.set(halfLayout, to, if held then half else 0.toShort)
        if held then MemorySegment.copy(q, 0, data, ValueLayout.JAVA_BYTE, to + 2, Q8Block)
        else loop(Q8Block)(i => data.set(ValueLayout.JAVA_BYTE, to + 2 + i, 0.toByte))
      }
    }
    t.copy(tpe = GgmlType.Q8_0, data = data)
