package scallama.model.inkling2

import scallama.Sizes
import scallama.{loop, sumOf}
import java.util.Arrays

/** The causal depthwise short convolution of the inkling2 loop family. Each channel sees
  * its own `nConv` inputs and, when the layer has them, `nConv` dynamic taps for each kv
  * head. The function is pure: it reads the history held by the layer's cache slot and
  * returns a copy with its channels shifted. Every accumulation runs in double precision
  * over the joined window `x` of the slot's past inputs and the current tokens.
  *
  * The history is the whole state of the layer's cache slot: `nSconv` channels of `nConv-1`
  * inputs each, in ascending time order. This convolution owns only channels `offset` until
  * `offset+nCh` of the history, so the rest is copied through untouched.
  */
object Inkling2Conv:

  /** Convolves `cur(t)(c)` causally with the per-channel `weight` and, when `dynamic` is
    * present, with the per-token `dynamic(t)` taps of the channel's kv head:
    * out(t)(c) = (x(t+nConv-1) + Σₖ weight(c·nConv+k)·x(t+k)
    *              + Σ_L dynamic(t)(h·nConv+L)·x(t+nConv-1-L)) · scale,
    * with scale = 1/√(nConv+1) without dynamic taps and 1/√(2·nConv+1) with them. The
    * static taps are read oldest first and the dynamic taps current first. The returned
    * history holds, for each owned channel, the last `nConv-1` inputs, oldest first.
    */
  def convolve(
      cur: IndexedSeq[Array[Float]],
      weight: Array[Float],
      dynamic: Option[IndexedSeq[Array[Float]]],
      headDim: Int,
      history: Array[Float],
      offset: Int,
      nConv: Int
  ): (IndexedSeq[Array[Float]], Array[Float]) =
    val nCh    = cur.head.length
    val tokens = cur.length
    val past   = nConv - 1
    val scale  = 1.0 / Math.sqrt((if dynamic.isDefined then 2.0 else 1.0) * nConv + 1.0)

    // The joined input of each owned channel: past history entries first, then the tokens.
    // For j < past, x(j) = history(...); for j = past + t, x(j) = cur(t)(c). Only the owned
    // channels are gathered.
    val joined = new Array[Float](Sizes.elements(nCh, past + tokens))
    loop(nCh) { c =>
      val base = (offset + c) * past
      loop(past) { j => joined(c * (past + tokens) + j) = history(base + j) }
      loop(tokens) { t => joined(c * (past + tokens) + past + t) = cur(t)(c) }
    }

    val outputs = Array.tabulate(tokens, nCh)((t, c) =>
      val window = c * (past + tokens) + t
      val self   = joined(window + past).toDouble
      val static = sumOf(nConv) { k => weight(c * nConv + k).toDouble * joined(window + k) }
      val taps   = dynamic.fold(0.0) { dyn =>
        val h = c / headDim
        sumOf(nConv) { L => dyn(t)(h * nConv + L).toDouble * joined(window + past - L) }
      }
      ((self + static + taps) * scale).toFloat
    )
    val out = Vector.tabulate(tokens)(t => outputs(t))

    val next = Arrays.copyOf(history, history.length)
    loop(nCh) { c =>
      val written = c * (past + tokens)
      loop(past) { j => next((offset + c) * past + j) = joined(written + tokens + j) }
    }
    (out, next)
