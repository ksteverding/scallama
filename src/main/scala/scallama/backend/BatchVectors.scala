package scallama.backend

import scallama.loop
import jdk.incubator.vector.{DoubleVector, FloatVector}

/** Each vector lane computes a different query. Keep the four partial sums and the separate
  * multiply and add of `CpuBackend.dot`, including its final order. Reducing across lanes or
  * using an FMA here changes the reference answers.
  */
private[backend] object BatchVectors:
  private val floats = FloatVector.SPECIES_PREFERRED
  private val doubles = DoubleVector.SPECIES_PREFERRED
  val lanes: Int = floats.length()

  /** Two adjacent output rows use the same column of input values. */
  def pair(columns: Array[Float], weights: Array[Float], first: Int, second: Int, dim: Int, out: Array[Float]): Unit =
    var a, b, c, d, e, f, g, h = FloatVector.zero(floats)
    loop(dim / 4) { part =>
      val j = 4 * part
      inline def column(inline i: Int) = FloatVector.fromArray(floats, columns, (j + i) * lanes)
      val x = column(0)
      a = a.add(x.mul(weights(first + j)))
      e = e.add(x.mul(weights(second + j)))
      val y = column(1)
      b = b.add(y.mul(weights(first + j + 1)))
      f = f.add(y.mul(weights(second + j + 1)))
      val z = column(2)
      c = c.add(z.mul(weights(first + j + 2)))
      g = g.add(z.mul(weights(second + j + 2)))
      val w = column(3)
      d = d.add(w.mul(weights(first + j + 3)))
      h = h.add(w.mul(weights(second + j + 3)))
    }
    a.add(b).add(c).add(d).intoArray(out, 0)
    e.add(f).add(g).add(h).intoArray(out, lanes)

  private val stride = doubles.length()
  def mixes(dim: Int): Boolean = dim % (4 * stride) == 0

  /** Keeps four vector accumulators for each of two queries in registers while visiting a
    * block of values. Each accumulator still adds the keys in order.
    */
  def mix(v: Array[Double], dim: Int, start: Int, rows: Int, a: Array[Double], b: Array[Double],
      first: Array[Double], second: Array[Double]): Unit =
    loop(0, dim, 4 * stride) { d =>
      inline def read(x: Array[Double], base: Int, inline i: Int) =
        DoubleVector.fromArray(doubles, x, base + d + i * stride)
      var x0 = read(first, 0, 0)
      var y0 = read(second, 0, 0)
      var x1 = read(first, 0, 1)
      var y1 = read(second, 0, 1)
      var x2 = read(first, 0, 2)
      var y2 = read(second, 0, 2)
      var x3 = read(first, 0, 3)
      var y3 = read(second, 0, 3)
      loop(rows) { j =>
        val p = a(start + j)
        val q = b(start + j)
        val v0 = read(v, j * dim, 0)
        x0 = x0.add(v0.mul(p))
        y0 = y0.add(v0.mul(q))
        val v1 = read(v, j * dim, 1)
        x1 = x1.add(v1.mul(p))
        y1 = y1.add(v1.mul(q))
        val v2 = read(v, j * dim, 2)
        x2 = x2.add(v2.mul(p))
        y2 = y2.add(v2.mul(q))
        val v3 = read(v, j * dim, 3)
        x3 = x3.add(v3.mul(p))
        y3 = y3.add(v3.mul(q))
      }
      x0.intoArray(first, d + 0 * stride)
      x1.intoArray(first, d + 1 * stride)
      x2.intoArray(first, d + 2 * stride)
      x3.intoArray(first, d + 3 * stride)
      y0.intoArray(second, d + 0 * stride)
      y1.intoArray(second, d + 1 * stride)
      y2.intoArray(second, d + 2 * stride)
      y3.intoArray(second, d + 3 * stride)
    }
