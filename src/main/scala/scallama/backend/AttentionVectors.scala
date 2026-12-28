package scallama.backend

import scallama.{loop, MulAddLanes}
import jdk.incubator.vector.{ByteVector, FloatVector, VectorOperators as Op}

/** The matrix product works on four queries and two vectors of positions (or of value
  * columns) at a time. Each load of a cache vector feeds four heads. The eight independent
  * sums stay in registers.
  */
private[backend] object AttentionVectors:
  import CpuAttention.Heads

  private val floats = FloatVector.SPECIES_PREFERRED
  private val lanes = floats.length()
  require(KvPages.BlockSize % lanes == 0, s"a full attention page must divide evenly into vectors of $lanes lanes")
  val eightHeads = lanes >= Heads

  private val bytes = if lanes >= 16 then ByteVector.SPECIES_128 else ByteVector.SPECIES_64

  /** Aligned complete Q8 blocks are widened directly into the staging array. */
  def decodeHead(data: Array[Byte], row: Int, col: Int, dim: Int, dest: Array[Float], at: Int): Unit =
    import scallama.gguf.GgmlType.{Q8Bytes, Q8ScaleBytes, Q8Values}
    if (col | dim) % Q8Values != 0 || (lanes != 8 && lanes != 16) then
      CpuQ8Kv.decodeHead(data, row, col, dim, dest, at)
    else loop(0, dim, Q8Values) { d =>
      val block = row + (col + d) / Q8Values * Q8Bytes
      val scale = java.lang.Float.float16ToFloat(((data(block) & 255) | (data(block + 1) << 8)).toShort)
      loop(0, Q8Values, lanes) { i =>
        val codes = ByteVector.fromArray(bytes, data, block + Q8ScaleBytes + i)
        codes.convertShape(Op.B2F, floats, 0).reinterpretAsFloats().mul(scale).intoArray(dest, at + d + i)
      }
    }

  /** Scales the scores of a full page with no cap in place and returns the largest. It
    * keeps one maximum per lane across the page and reduces the lanes at the end.
    */
  def maximum(scores: Array[Float], at: Int, size: Int, scale: Float): Float =
    var best = FloatVector.broadcast(floats, Float.NegativeInfinity)
    loop(0, size, lanes) { j =>
      val scaled = FloatVector.fromArray(floats, scores, at + j).mul(scale)
      scaled.intoArray(scores, at + j)
      best = best.max(scaled)
    }
    best.reduceLanes(Op.MAX)

  def weights(scores: Array[Float], at: Int, size: Int, top: Float): Unit =
    import AttentionExp.*
    inline def broadcast(value: Float) = FloatVector.broadcast(floats, value)
    loop(0, size, lanes) { j =>
      val x = FloatVector.fromArray(floats, scores, at + j).sub(top).max(Min)
      val rounded = MulAddLanes(x, broadcast(Log2E), broadcast(Bias))
      val r = MulAddLanes(rounded.sub(Bias), broadcast(MinusLn2), x)
      val scale = rounded.reinterpretAsInts().add(ExponentBias).lanewise(Op.LSHL, 23).reinterpretAsFloats()
      val fifth = MulAddLanes(r, broadcast(1f / 720), broadcast(1f / 120))
      val fourth = MulAddLanes(r, fifth, broadcast(1f / 24))
      val third = MulAddLanes(r, fourth, broadcast(1f / 6))
      val second = MulAddLanes(r, third, broadcast(0.5f))
      val first = MulAddLanes(r, second, broadcast(1f))
      MulAddLanes(r, first, broadcast(1f)).mul(scale).mul(Down).intoArray(scores, at + j)
    }

  /** The vector lanes hold a group of eight query heads, and eight key rows are
    * accumulated at once. The query layout stays the same for the whole history.
    */
  def singleScores(k: Array[Float], dim: Int, queries: Array[Float],
      low: Int, high: Int, temp: Array[Float], scores: Array[Float]): Unit =
    val eight = FloatVector.SPECIES_256
    val whole = high - (high - low) % 8
    loop(low, whole, 8) { j =>
      val row = j * dim
      var a, b, c, d, e, f, g, h = FloatVector.zero(eight)
      loop(dim) { i =>
        val x = FloatVector.fromArray(eight, queries, i * Heads)
        inline def key(inline r: Int) = FloatVector.broadcast(eight, k(row + r * dim + i))
        a = MulAddLanes(x, key(0), a)
        b = MulAddLanes(x, key(1), b)
        c = MulAddLanes(x, key(2), c)
        d = MulAddLanes(x, key(3), d)
        e = MulAddLanes(x, key(4), e)
        f = MulAddLanes(x, key(5), f)
        g = MulAddLanes(x, key(6), g)
        h = MulAddLanes(x, key(7), h)
      }
      a.intoArray(temp, j * Heads)
      b.intoArray(temp, (j + 1) * Heads)
      c.intoArray(temp, (j + 2) * Heads)
      d.intoArray(temp, (j + 3) * Heads)
      e.intoArray(temp, (j + 4) * Heads)
      f.intoArray(temp, (j + 5) * Heads)
      g.intoArray(temp, (j + 6) * Heads)
      h.intoArray(temp, (j + 7) * Heads)
    }
    loop(whole, high, 1) { j =>
      var total = FloatVector.zero(eight)
      loop(dim) { i =>
        val x = FloatVector.fromArray(eight, queries, i * Heads)
        total = MulAddLanes(x, FloatVector.broadcast(eight, k(j * dim + i)), total)
      }
      total.intoArray(temp, j * Heads)
    }
    loop(Heads)(h => loop(low, high, 1)(j => scores(h * KvPages.BlockSize + j) = temp(j * Heads + h)))

  def product(a: Array[Float], at: Int, pitch: Int, b: Array[Float], stride: Int, bt: Int,
      inner: Int, cols: Int, rows: Int, dest: Array[Float], offset: Int): Unit =
    if rows % 4 != 0 || cols % (2 * lanes) != 0 then
      CpuAttention.scalar(a, at, pitch, b, stride, bt, inner, cols, rows, dest, offset)
    else loop(0, rows, 4) { r =>
      loop(0, cols, 2 * lanes) { c =>
        val zero = FloatVector.zero(floats)
        var a0, a1, b0, b1, c0, c1, d0, d1 = zero
        loop(inner) { k =>
          val pos = bt + k * stride + c
          val l = FloatVector.fromArray(floats, b, pos)
          val h = FloatVector.fromArray(floats, b, pos + lanes)
          val row = at + r * pitch + k
          val x = FloatVector.broadcast(floats, a(row))
          val y = FloatVector.broadcast(floats, a(row + pitch))
          val z = FloatVector.broadcast(floats, a(row + 2 * pitch))
          val w = FloatVector.broadcast(floats, a(row + 3 * pitch))
          a0 = MulAddLanes(l, x, a0)
          a1 = MulAddLanes(h, x, a1)
          b0 = MulAddLanes(l, y, b0)
          b1 = MulAddLanes(h, y, b1)
          c0 = MulAddLanes(l, z, c0)
          c1 = MulAddLanes(h, z, c1)
          d0 = MulAddLanes(l, w, d0)
          d1 = MulAddLanes(h, w, d1)
        }
        val out = offset + r * cols + c
        a0.intoArray(dest, out)
        a1.intoArray(dest, out + lanes)
        b0.intoArray(dest, out + cols)
        b1.intoArray(dest, out + cols + lanes)
        c0.intoArray(dest, out + 2 * cols)
        c1.intoArray(dest, out + 2 * cols + lanes)
        d0.intoArray(dest, out + 3 * cols)
        d1.intoArray(dest, out + 3 * cols + lanes)
      }
    }
