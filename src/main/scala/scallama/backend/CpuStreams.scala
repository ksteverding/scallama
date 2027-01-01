package scallama.backend

import scallama.Sizes
import scallama.{loop, sumOf}

private[backend] object CpuStreams:
  // Qwen4 floors the magnitude under the signed square root. A score of zero still gives half the value.
  inline val NgramFloor = 1e-6

/** The CPU backend's arithmetic on several residual streams (`Backend.mixStreams` and its
  * neighbours), written to be easy to read. The GPU kernels are checked against it.
  * `product(w, x, rows, out)` multiplies `rows` rows of `x` by `w`.
  */
private[backend] final class CpuStreams(product: (CpuBackend.Matrix, Array[Float], Int, Array[Float]) => Unit):
  private def sigmoid(v: Double): Double = 1.0 / (1.0 + Math.exp(-v))
  private def silu(v: Double): Double    = v * sigmoid(v)

  /** Normalizes every stream of the first `n` rows and multiplies each by its gain. */
  private def normalized(x: Array[Float], n: Int, size: StreamSize, eps: Float, gain: Array[Float]): Array[Float] =
    import size.{count, dim}
    val out = new Array[Float](Sizes.elements(n, size.width))
    loop(n * count) { vector =>
      val at    = vector * dim
      val scale = 1.0 / Math.sqrt(sumOf(dim)(i => x(at + i).toDouble * x(at + i)) / dim + eps)
      val gains = (vector % count) * dim
      loop(dim)(i => out(at + i) = (x(at + i) * scale * gain(gains + i)).toFloat)
    }
    out

  def spread(x: Array[Float], n: Int, size: StreamSize, state: Array[Float]): Unit =
    loop(n * size.count)(vector => System.arraycopy(x, vector / size.count * size.dim, state, vector * size.dim, size.dim))

  def mix(state: Array[Float], n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[CpuBackend.Matrix], mixed: Array[Float], into: Array[Float]): Unit =
    import size.{count, dim, width}
    val streams = normalized(state, n, size, eps, mixer.gain.data)
    val low     = new Array[Float](Sizes.elements(n, mixer.down.rows))
    product(mixer.down, streams, n, low)
    loop(low.length)(i => low(i) = silu(low(i).toDouble / count).toFloat)
    val gate = new Array[Float](Sizes.elements(n, width))
    product(mixer.up, low, n, gate)
    loop(n) { row =>
      loop(dim) { i =>
        mixed(row * dim + i) = (sumOf(count) { s =>
          val at = row * width + s * dim + i
          streams(at) * sigmoid(gate(at))
        } / count).toFloat
      }
    }
    for weights <- mixer.streamGates do
      val shares = new Array[Float](Sizes.elements(n, count))
      product(weights, streams, n, shares)
      loop(n * count)(i => into(i) = (2.0 * sigmoid(shares(i).toDouble / count)).toFloat)

  def add(state: Array[Float], n: Int, size: StreamSize, out: Array[Float], shares: Array[Float]): Unit =
    import size.{count, dim}
    loop(n * count) { vector =>
      val (at, from, share) = (vector * dim, vector / count * dim, shares(vector))
      loop(dim)(i => state(at + i) += out(from + i) * share)
    }

  /** @param histories for each segment, the last normalized rows of its sequence, oldest first */
  def ngrams(state: Array[Float], rows: Array[Float], n: Int, histories: Seq[(Array[Float], Span)], size: StreamSize, eps: Float,
      weights: NgramWeights[CpuBackend.Matrix], kernel: Int, dilation: Int): Unit =
    import size.{count, dim, width}
    val (keys, value) = (new Array[Float](Sizes.elements(n, width)), new Array[Float](Sizes.elements(n, dim)))
    product(weights.key, rows, n, keys)
    product(weights.value, rows, n, value)
    val key   = normalized(keys, n, size, eps, weights.keyGain.data)
    val query = normalized(state, n, size, eps, weights.queryGain.data)
    val added = new Array[Float](Sizes.elements(n, width))
    loop(n * count) { vector =>
      val at    = vector * dim
      val s     = sumOf(dim)(i => key(at + i).toDouble * query(at + i)) / Math.sqrt(dim)
      val share = sigmoid(Math.signum(s) * Math.sqrt(Math.max(Math.abs(s), CpuStreams.NgramFloor)))
      loop(dim)(i => added(at + i) = (value(vector / count * dim + i) * share).toFloat)
    }
    val steady = normalized(added, n, size, eps, weights.convGain.data)
    val taps   = weights.taps.data
    val kept   = (kernel - 1) * dilation
    for (history, span) <- histories do
      // The rows of the sequence that the convolution reaches: the kept rows, then the rows of the segment.
      val reach = new Array[Float](Sizes.elements(kept + span.n, width))
      System.arraycopy(history, 0, reach, 0, kept * width)
      System.arraycopy(steady, span.row0 * width, reach, kept * width, span.n * width)
      loop(span.n) { t =>
        val at = (span.row0 + t) * width
        loop(width) { c =>
          val sum = sumOf(kernel)(k => taps(c * kernel + k).toDouble * reach((t + k * dilation) * width + c))
          state(at + c) += added(at + c) + silu(sum).toFloat
        }
      }
      System.arraycopy(reach, span.n * width, history, 0, kept * width)
