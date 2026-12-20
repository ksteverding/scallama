package scallama.backend

import scallama.{loop, sumOf}
import scallama.backend.CpuBackend.{dot, dotWith, parallel, Kv, Matrix}

/** Scalar oracle for the processor-attention property and paired timing. */
private[backend] object ReferenceAttention:
  def apply(q: Array[Float], cache: Kv, layer: Int, span: Span, heads: Int, kvHeads: Int,
      headDim: Int, scale: Float, window: Int, out: Array[Float], sinks: Option[Matrix], cap: Option[Float]): Unit =
    val storage = cache.layout.layers(layer)
    val stride = KvCacheType.q8RowBytes(storage.width).toInt
    val group = heads / kvHeads // query heads that share a key/value head
    // A pool lies wholly behind every query, and attention counts on that: a query sees all of
    // it, whatever page is in which slot.
    for pool <- cache.pool if pool.pooled(layer) do
      require(span.pos0 >= pool.until, s"queries of a pooled layer lie behind its pool, from row ${pool.until}")
    // One query vector at a time: a row's head.
    parallel(span.n * heads) { query =>
      val (t, head) = (query / heads, query % heads)
      val at        = (span.row0 * heads + query) * headDim
      // The positions this query sees: its window, up to itself or to the end of the span.
      val until  = span.untilKey(t, window)
      val from   = span.firstKey(t, window)
      val col = head / group * headDim
      val scores = Array.tabulate(until - from) { j =>
        val scaled = CpuPagedKv.row(cache, storage.slot(from + j)) { (block, row) =>
          block.packed match
            case None => dot(q, at, block.k(layer), row * storage.width + col, headDim)
            case Some(packed) =>
              val keys = packed.k(layer)
              dotWith(q, at, headDim)(d => CpuQ8Kv.value(keys, row * stride, col + d))
        } * scale
        cap.fold(scaled)(bound => (bound * Math.tanh(scaled.toDouble / bound)).toFloat)
      }
      // Each query head gets one extra softmax logit whose value vector is zero.
      val sink = sinks.fold(Float.NegativeInfinity)(_.data(head))
      val top = Math.max(scores.max, sink)
      def mass(score: Float): Double = if score == top then 1.0 else Math.exp(score.toDouble - top)
      val weighted = new Array[Double](headDim)
      val real = sumOf(scores.length) { j =>
        val w = mass(scores(j))
        CpuPagedKv.row(cache, storage.slot(from + j)) { (block, row) =>
          block.packed match
            case None =>
              val values = block.v(layer)
              loop(headDim)(d => weighted(d) += w * values(row * storage.width + col + d))
            case Some(packed) =>
              val values = packed.v(layer)
              loop(headDim)(d => weighted(d) += w * CpuQ8Kv.value(values, row * stride, col + d))
        }
        w
      }
      val total = real + (if sink == Float.NegativeInfinity then 0.0 else mass(sink))
      loop(headDim)(d => out(at + d) = (weighted(d) / total).toFloat)
    }
