package scallama

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.ByteOrder.LITTLE_ENDIAN
import scallama.gguf.{GgmlType, TensorInfo}

private[scallama] object ExpertFixture:
  /** The tensors of a file that has `t`: itself and, where it has factors, those beside it. */
  def stored(t: TensorInfo): Seq[MadeUpGguf.Tensor] =
    MadeUpGguf.Tensor(t.name, t.shape.toSeq, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq) +:
      t.factors.map(f => MadeUpGguf.Tensor(t.name.stripSuffix("weight") + "scale", Seq(f.length), f32 = f.toSeq)).toSeq

  /** Gives the IQ1_M block at `base` the scale that lies in the top four bits of its last four 16-bit words. */
  def scaleIq1m(data: MemorySegment, base: Long, value: Float): Unit =
    for i <- 0 until 4 do
      val at = base + 49 + 2 * i
      data.set(ValueLayout.JAVA_BYTE, at, ((data.get(ValueLayout.JAVA_BYTE, at) & 15) | ((java.lang.Float.floatToFloat16(value) >>> (4 * i)) & 15) << 4).toByte)

  /** Random blocks of a quantized format with scales in a sensible range. */
  def quantized(name: String, shape: IArray[Int], tpe: GgmlType, seed: Long, arena: Arena = Arena.global()): TensorInfo =
    val rng   = new scala.util.Random(seed)
    val bytes = new Array[Byte](shape.product / tpe.blockElems * tpe.blockBytes)
    rng.nextBytes(bytes)
    val data = arena.allocate(bytes.length, 64)
    data.copyFrom(MemorySegment.ofArray(bytes))
    def half(at: Long, value: Float): Unit = data.set(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN), at, java.lang.Float.floatToFloat16(value))
    for block <- 0 until bytes.length / tpe.blockBytes do
      val base = block.toLong * tpe.blockBytes
      tpe match
        case GgmlType.Q2_K =>
          half(base + 80, 0.005f + rng.nextFloat() * 0.005f)
          half(base + 82, 0.01f + rng.nextFloat() * 0.01f)
        case GgmlType.Q3_K => half(base + 108, (rng.nextFloat() - 0.5f) * 0.005f)
        case GgmlType.Q4_K =>
          half(base, 0.001f + rng.nextFloat() * 0.001f)
          half(base + 2, 0.005f + rng.nextFloat() * 0.005f)
        case GgmlType.F8_E4M3 => data.set(ValueLayout.JAVA_BYTE, base, (rng.nextInt(0x30) + 128 * rng.nextInt(2)).toByte)
        case GgmlType.MXFP4 => data.set(ValueLayout.JAVA_BYTE, base, (118 + rng.nextInt(4)).toByte)
        case GgmlType.NVFP4 => for i <- 0 until 4 do data.set(ValueLayout.JAVA_BYTE, base + i, (0x20 + rng.nextInt(0x38)).toByte)
        case GgmlType.Q6_K => half(base + 208, 0.0002f + rng.nextFloat() * 0.0002f)
        case GgmlType.F16 => half(base, (rng.nextFloat() - 0.5f) * 0.2f)
        case GgmlType.F32 => data.set(ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(LITTLE_ENDIAN), base, rng.nextFloat() - 0.5f)
        case GgmlType.BF16 => data.set(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(LITTLE_ENDIAN), base,
          (java.lang.Float.floatToIntBits(rng.nextFloat() - 0.5f) >>> 16).toShort)
        case GgmlType.Q4_1 | GgmlType.Q5_1 | GgmlType.Q5_K =>
          half(base, 0.002f)
          half(base + 2, 0.001f)
        case GgmlType.IQ1_M => scaleIq1m(data, base, 0.005f + rng.nextFloat() * 0.005f)
        // Weights of the size that IQ4_XS has here: their points are no more than 62 and their scales than 16 times this.
        case GgmlType.IQ2_XXS | GgmlType.IQ2_XS | GgmlType.IQ2_S | GgmlType.IQ3_XXS | GgmlType.IQ3_S => half(base, 0.005f + rng.nextFloat() * 0.005f)
        case _ => half(base, 0.0005f + rng.nextFloat() * 0.0005f)
    // NVFP4 matrices have a factor each beside them in the file.
    val factors =
      if tpe == GgmlType.F8_E4M3 then Some(IArray(0.25f))
      else Option.when(tpe == GgmlType.NVFP4)(IArray.fill(if shape.length == 3 then shape(0) else 1)(0.0005f + rng.nextFloat() * 0.0005f))
    TensorInfo(name, shape, tpe, data, factors)
