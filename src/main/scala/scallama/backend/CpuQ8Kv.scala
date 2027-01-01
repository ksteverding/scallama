package scallama.backend

import scallama.Sizes
import scallama.{argMax, loop}
import scallama.gguf.GgmlType.Q8ScaleBytes
import java.lang.Float.{float16ToFloat, floatToFloat16}

/** Packed keys and values, one byte array per layer and plane. */
final class CpuQ8Kv private[backend] (layout: KvLayout):
  private def layers = IArray.from(layout.layers.map(l => new Array[Byte](Math.toIntExact(CpuQ8Kv.layerBytes(l)))))
  val k: IArray[Array[Byte]] = layers
  val v: IArray[Array[Byte]] = layers

private[scallama] object CpuQ8Kv:
  private val elements = KvCacheType.BlockValues
  private val bytes    = KvCacheType.BlockBytes

  def rotate(data: Array[Float], from: Int, count: Int): Unit =
    loop(count / elements)(i => Hadamard.turn(data, from + i * elements, elements))

  private val minScale = float16ToFloat(1.toShort)
  private val maxScale = float16ToFloat(0x7bff.toShort)

  def layerBytes(layer: KvLayer): Long = KvCacheType.q8RowBytes(layer.width) * layer.capacity

  private def finite(x: Float): Float =
    if x.isNaN then 0f else Math.clamp(x, -Float.MaxValue, Float.MaxValue)

  /** Quantizes using the scale actually stored in the little-endian block header. */
  def store(src: Array[Float], from: Int, dst: Array[Byte], slot: Int, rows: Int, width: Int): Unit =
    val blocks = Math.ceilDiv(width, elements)
    val stride = Math.toIntExact(KvCacheType.q8RowBytes(width))
    loop(rows) { row =>
      loop(blocks) { block =>
        val col = block * elements
        val n = (width - col).min(elements)
        val at = from + row * width + col
        val offset = (slot + row) * stride + block * bytes
        def magnitude(i: Int) = Math.abs(finite(src(at + i)))
        val peak = magnitude(argMax(n)(magnitude))
        val bits = if peak == 0f then 0.toShort else floatToFloat16(Math.clamp(peak / Byte.MaxValue, minScale, maxScale))
        dst(offset) = bits.toByte
        dst(offset + 1) = (bits >>> 8).toByte
        val scale = float16ToFloat(bits)
        loop(elements) { i =>
          dst(offset + Q8ScaleBytes + i) = if i >= n || scale == 0f then 0.toByte
            else Math.rint(Math.clamp(finite(src(at + i)) / scale, -Byte.MaxValue.toFloat, Byte.MaxValue.toFloat).toDouble).toByte
        }
      }
    }

  /** `rows` rows of `width` floats read from row `slot` of `data`: the scale times the code,
    * which is what attention reads from them. This is how rows turned or fingerprinted on the
    * host are read, on either backend.
    */
  def floats(data: Array[Byte], slot: Int, rows: Int, width: Int): Array[Float] =
    val stride = Math.toIntExact(KvCacheType.q8RowBytes(width))
    val got = new Array[Float](Sizes.elements(rows, width))
    loop(rows)(row => loop(width)(col => got(row * width + col) = value(data, (slot + row) * stride, col)))
    got

  /** Packs `rows` rows of `width` floats as they are stored: the bytes that `store` writes
    * starting at row 0.
    */
  def packed(src: Array[Float], rows: Int, width: Int): Array[Byte] =
    val got = new Array[Byte](Math.toIntExact(KvCacheType.q8RowBytes(width) * rows))
    store(src, 0, got, 0, rows, width)
    got

  /** A head can start or finish inside a quantization block. Read each scale once. */
  def decodeHead(data: Array[Byte], row: Int, col: Int, dim: Int, out: Array[Float], start: Int): Unit =
    loop(col / elements, Math.ceilDiv(col + dim, elements), 1) { block =>
      val at = row + block * bytes
      val scale = float16ToFloat(((data(at) & 255) | (data(at + 1) << 8)).toShort)
      val base = block * elements - col
      loop(0.max(-base), elements.min(dim - base), 1) { i =>
        out(start + base + i) = scale * data(at + Q8ScaleBytes + i)
      }
    }

  def value(data: Array[Byte], row: Int, col: Int): Float =
    val at = row + col / elements * bytes
    val bits = ((data(at) & 255) | (data(at + 1) << 8)).toShort
    float16ToFloat(bits) * data(at + Q8ScaleBytes + col % elements)
