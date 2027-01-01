package scallama.backend

import scallama.Sizes
import scallama.{loop, sumOf}
import scallama.model.inkling2.Inkling2Mix.StateEps

/** The CPU backend's arithmetic for a looped model (`LoopOps`), written to be easy to read.
  * The GPU kernels are checked against it. Sums are kept in double precision and rounded once.
  * `product(w, x, rows, out)` multiplies `rows` rows of `x` by `w`.
  */
private[backend] final class CpuLoop(product: (CpuBackend.Matrix, Array[Float], Int, Array[Float]) => Unit)
    extends LoopOps[Array[Float], CpuBackend.Matrix, DeltaMemory, CpuBackend.Kv, CpuBackend.ExpertSet]:
  import CpuBackend.{Kv, Matrix}
  private type Buf = Array[Float]

  /** One over the root mean square of the `dim` values of `x` starting at `at`. */
  private def unit(x: Buf, at: Int, dim: Int): Double = 1.0 / Math.sqrt(sumOf(dim)(i => x(at + i).toDouble * x(at + i)) / dim + StateEps)

  def mix(blocks: Within[Buf], count: Int, cur: Within[Buf], n: Int, dim: Int, queries: Matrix, outs: Seq[Buf]): Unit =
    require(queries.cols == dim && queries.rows == outs.length, s"${queries.rows} queries of ${queries.cols} for ${outs.length} mixes of $dim")
    val query = queries.data
    loop(n) { t =>
      // What one row reads: its newest block first, its oldest block last, and then its current state.
      val states = (count - 1 to 0 by -1).map(s => Within(blocks.rows, 1, t * blocks.stride + blocks.at + s * dim)) :+ Within(cur.rows, 1, t * cur.stride + cur.at)
      val units  = states.map(s => unit(s.rows, s.at, dim))
      for (out, j) <- outs.zipWithIndex do
        val scores = states.indices.map(s => sumOf(dim)(i => states(s).rows(states(s).at + i) * units(s) * query(j * dim + i)) / Math.sqrt(dim))
        val peak   = scores.max
        val shares = scores.map(score => Math.exp(score - peak))
        val all    = shares.sum
        loop(dim)(i => out(t * dim + i) = (sumOf(states.length)(s => shares(s) * units(s) * states(s).rows(states(s).at + i)) / all).toFloat)
    }

  def move(from: Within[Buf], to: Within[Buf], n: Int, dim: Int): Unit =
    loop(n)(t => System.arraycopy(from.rows, t * from.stride + from.at, to.rows, t * to.stride + to.at, dim))

  def control(cur: Buf, message: Buf, n: Int, dim: Int, gate: LoopGate[Matrix], out: Buf): Unit =
    val both = new Array[Float](Sizes.elements(n, 2, dim))
    loop(n) { t =>
      val (ofCur, ofMessage) = (unit(cur, t * dim, dim), unit(message, t * dim, dim))
      loop(dim) { i =>
        both(t * 2 * dim + i)       = (cur(t * dim + i) * ofCur).toFloat
        both(t * 2 * dim + dim + i) = (message(t * dim + i) * ofMessage).toFloat
      }
    }
    val low            = new Array[Float](Sizes.elements(n, gate.down.rows))
    val (gain, forget) = (new Array[Float](Sizes.elements(n, dim)), new Array[Float](Sizes.elements(n, dim)))
    product(gate.down, both, n, low)
    product(gate.gain, low, n, gain)
    product(gate.forget, low, n, forget)
    loop(n * dim)(i => out(i) = ((1.0 - Math.tanh(forget(i))) * cur(i) + Math.tanh(gain(i)) * message(i)).toFloat)

  def clip(x: Buf, n: Int, heads: Int, width: Int, scale: Option[Matrix], threshold: Float): Unit =
    loop(n * heads) { vector =>
      val (at, of) = (vector * width, vector % heads * width)
      scale.foreach(s => loop(width)(i => x(at + i) *= s.data(of + i)))
      val length = Math.sqrt(sumOf(width)(i => x(at + i).toDouble * x(at + i)))
      val shrink = threshold / Math.max(length, threshold.toDouble)
      loop(width)(i => x(at + i) = (x(at + i) * shrink).toFloat)
    }

  def convolve(x: Buf, runs: Seq[(DeltaMemory, Span)], slot: Int, offset: Int, channels: Int, taps: Matrix, kernel: Int, own: Option[OwnTaps[Buf]], out: Buf): Unit =
    require(out ne x, "a convolution writes to another buffer than it reads")
    val past  = kernel - 1
    val scale = 1.0 / Math.sqrt((if own.isDefined then 2.0 else 1.0) * kernel + 1.0)
    for (memory, span) <- runs do
      val kept = memory.inputs(slot)
      // Input `j` of a channel as this range reads it: the last `past` inputs of the sequence,
      // then the rows of the range.
      def input(c: Int, j: Int): Float = if j < past then kept((offset + c) * past + j) else x((span.row0 + j - past) * channels + c)
      loop(span.n) { t =>
        val row = span.row0 + t
        loop(channels) { c =>
          val fixed = sumOf(kernel)(k => taps.data(c * kernel + k).toDouble * input(c, t + k))
          val made  = own.fold(0.0) { o =>
            val head = (row * (channels / o.headDim) + c / o.headDim) * kernel
            sumOf(kernel)(back => o.values(head + back).toDouble * input(c, t + past - back))
          }
          out(row * channels + c) = ((input(c, t + past) + fixed + made) * scale).toFloat
        }
      }
      if past > 0 then
        for mark <- memory.after do
          require(mark.rows > 0 && mark.rows <= span.n, s"cannot save convolution history after ${mark.rows} of ${span.n} rows")
          val saved = Array.tabulate(channels * past)(i => input(i / past, mark.rows + i % past))
          System.arraycopy(saved, 0, mark.state.inputs(slot), offset * past, saved.length)
        val last = Array.tabulate(channels * past)(i => input(i / past, span.n + i % past))
        System.arraycopy(last, 0, kept, offset * past, last.length)

  def attend(q: Buf, relative: Buf, sinks: Buf, runs: Seq[(Kv, Span)], layer: Int, shape: RelativeHeads, bias: Matrix, out: Buf): Unit =
    import shape.{extent, headDim, heads, kvHeads, window}
    require(bias.rows >= extent && bias.cols == shape.relative, s"weights of ${bias.rows} distances of ${bias.cols} for $shape")
    for (cache, span) <- runs do
      require(cache.paging.isEmpty && cache.packed.isEmpty, "the processor reads a looped layer's keys from a plain cache of floats")
      val kept           = cache.layout.layers(layer)
      val (keys, values) = (cache.k(layer), cache.v(layer))
      CpuBackend.parallel(span.n * heads) { vector =>
        val (row, position, head) = (span.row0 + vector / heads, span.pos0 + vector / heads, vector % heads)
        val (at, of)              = ((row * heads + head) * headDim, head / (heads / kvHeads) * headDim)
        val first                 = Math.max(0L, position.toLong - window + 1).toInt
        val growth                = shape.growth.fold(1.0)(_.at(position).toDouble)
        def stored(key: Int): Int = kept.slot(key) * kept.width + of
        val scores = Array.tabulate(position - first + 1) { s =>
          val distance = position - first - s
          val product  = sumOf(headDim)(d => q(at + d).toDouble * keys(stored(first + s) + d)) / Math.sqrt(headDim)
          val weighed  = if distance >= extent then 0.0
            else sumOf(shape.relative)(r => bias.data(distance * shape.relative + r).toDouble * relative((row * heads + head) * shape.relative + r))
          growth * (product + weighed) - sinks(row * heads + head)
        }
        // The score that reads nothing is zero, so the largest score is at least zero.
        val top    = Math.max(0.0, scores.max)
        val shares = scores.map(score => Math.exp(score - top))
        val all    = Math.exp(-top) + shares.sum
        loop(headDim)(d => out(at + d) = (sumOf(shares.length)(s => shares(s) * values(stored(first + s) + d)) / all).toFloat)
      }
