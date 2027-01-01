package scallama.model.inkling2

import scallama.Sizes
import scallama.{dot, loop, sumOf}
import java.util.Arrays

/** What one cache slot keeps of a sequence. It holds the convolution history that the
  * layer's short convolutions read: `(nConv-1)` steps of `nSconvChannels` floats, in
  * ascending time order. For every token the slot has seen, it also holds the key and the
  * value that the layer made of it, and the position it stood at.
  */
final case class SlotState(
    history: Array[Float],
    keys: Vector[Array[Float]],
    values: Vector[Array[Float]],
    positions: Vector[Int],
)

object SlotState:

  /** The state of a sequence that the slot has never seen. The convolution history is all
    * zeros, and nothing is stored.
    */
  def empty(c: Inkling2Config): SlotState =
    SlotState(
      history = new Array[Float](Sizes.elements(c.nConv - 1, c.nSconvChannels)),
      keys = Vector.empty,
      values = Vector.empty,
      positions = Vector.empty,
    )

/** The attention of one call of one layer for a batch of tokens of one sequence, as a
  * reference: every sum runs in double precision and every function is pure. In each
  * per-token vector, the heads are consecutive slices. Head `h` covers `h*width` until
  * `(h+1)*width`, for the head width of the tensor in question.
  *
  * The layer's queries, keys, values and relative input are the per-token layer inputs of Q,
  * K and V. Each has `nEmbd` floats, after the mix and the norm. A windowed layer sees one
  * input where a full layer sees three, so it passes the same array to each.
  */
object Inkling2Attention:

  /** The queries of the batch. Each token's input is multiplied by `attnQ`, and every head is
    * clipped to the qk clip threshold by its own scale. Only in a full layer, where positions
    * reach past every window, each query is also scaled by the position's `tau`.
    */
  def queries(
      c: Inkling2Config,
      layer: Inkling2Layer,
      swa: Boolean,
      q: IndexedSeq[Array[Float]],
      positions: IndexedSeq[Int],
  ): IndexedSeq[Array[Float]] =
    import c.*
    val width = nHead * headDim
    q.indices.map { t =>
      val raw     = Inkling2Ops.matvec(layer.attnQ, nEmbd, width, q(t))
      val clipped = clipHeads(raw, nHead, headDim, Some(layer.attnQClip), qkClip)
      if !swa then
        val scale = Inkling2Ops.tau(positions(t), logScaleFloor, logScaleAlpha)
        loop(width) { i => clipped(i) *= scale }
        clipped
      else clipped
    }

  /** The keys of the batch. Each token's input is multiplied by `attnK`, then the causal short
    * convolution runs over the slot's history and the batch. In a full layer, the convolution
    * also uses the dynamic taps that the layer's projection makes. Every head is clipped to
    * the qk clip threshold. Returns the keys and the convolution history with the key
    * channels carried forward.
    */
  def keys(
      c: Inkling2Config,
      layer: Inkling2Layer,
      swa: Boolean,
      k: IndexedSeq[Array[Float]],
      history: Array[Float],
  ): (IndexedSeq[Array[Float]], Array[Float]) =
    import c.*
    val projected = k.map(x => Inkling2Ops.matvec(layer.attnK, nEmbd, nHeadKv * headDim, x))
    val dynamic =
      if swa then None
      else Some(k.map(x => Inkling2Ops.matvec(layer.attnKConvProj.get, nEmbd, nConv * nHeadKv, x)))
    val (conv, next) =
      Inkling2Conv.convolve(projected, layer.attnKConv, dynamic, headDim, history, 0, nConv)
    (conv.map(token => clipHeads(token, nHeadKv, headDim, None, qkClip)), next)

  /** The values of the batch. Each token's input is multiplied by `attnV`, then the same short
    * convolution runs over the value channels, with its dynamic taps in a full layer. Every
    * head is normalized to its root mean square. Returns the values and the history with the
    * value channels carried forward.
    */
  def values(
      c: Inkling2Config,
      layer: Inkling2Layer,
      swa: Boolean,
      v: IndexedSeq[Array[Float]],
      history: Array[Float],
  ): (IndexedSeq[Array[Float]], Array[Float]) =
    import c.*
    val projected = v.map(x => Inkling2Ops.matvec(layer.attnV, nEmbd, nHeadKv * headDim, x))
    val dynamic =
      if swa then None
      else Some(v.map(x => Inkling2Ops.matvec(layer.attnVConvProj.get, nEmbd, nConv * nHeadKv, x)))
    val (conv, next) =
      Inkling2Conv.convolve(projected, layer.attnVConv, dynamic, headDim, history, nHeadKv * headDim, nConv)
    (conv.map(token => normHeads(token, nHeadKv, headDim, rmsEps)), next)

  /** The relative input of the batch. Each token's query input is multiplied by `attnRel`,
    * and every head is clipped to the relative clip threshold by its own scale. Only in a
    * full layer, each relative input is also scaled by the position's `tau`, as the queries
    * are.
    */
  def relatives(
      c: Inkling2Config,
      layer: Inkling2Layer,
      swa: Boolean,
      q: IndexedSeq[Array[Float]],
      positions: IndexedSeq[Int],
  ): IndexedSeq[Array[Float]] =
    import c.*
    val width = nRelative * nHead
    q.indices.map { t =>
      val raw     = Inkling2Ops.matvec(layer.attnRel, nEmbd, width, q(t))
      val clipped = clipHeads(raw, nHead, nRelative, Some(layer.attnRelClip), relativeClip)
      if !swa then
        val scale = Inkling2Ops.tau(positions(t), logScaleFloor, logScaleAlpha)
        loop(width) { i => clipped(i) *= scale }
        clipped
      else clipped
    }

  /** One call of the layer for a batch of tokens. It computes the queries, keys, values,
    * relative inputs and sinks of the batch. Every token attends to every key that the slot
    * has stored, its own keys included, at or before its position. Then come the gate, the
    * output matrix and the post-convolution. Returns the layer's outputs and the slot's state
    * with the batch added to it.
    */
  def run(
      c: Inkling2Config,
      layer: Inkling2Layer,
      swa: Boolean,
      q: IndexedSeq[Array[Float]],
      k: IndexedSeq[Array[Float]],
      v: IndexedSeq[Array[Float]],
      positions: IndexedSeq[Int],
      state: SlotState,
  ): (IndexedSeq[Array[Float]], SlotState) =
    import c.*
    val nRep  = nHead / nHeadKv
    val range = if swa then slidingWindow else nRelativeExtent

    val qs          = queries(c, layer, swa, q, positions)
    val (ks, afterK) = keys(c, layer, swa, k, state.history)
    val (vs, afterV) = values(c, layer, swa, v, afterK)
    val rs          = relatives(c, layer, swa, q, positions)
    val sinks       = q.indices.map(t => Inkling2Ops.matvec(layer.attnSinkProj, nEmbd, nHead, q(t)))

    // The batch's keys and values join the store before any token attends. Thus a token sees
    // its own key, and every stored key at or before its own position.
    val storedKeys       = state.keys ++ ks
    val storedValues     = state.values ++ vs
    val storedPositions  = state.positions ++ positions
    val attended         = qs.indices.map { t =>
      val p = positions(t)
      val allowed = storedPositions.indices.filter { j =>
        val pj = storedPositions(j)
        pj <= p && (!swa || p - pj < slidingWindow)
      }
      val token = new Array[Float](Sizes.elements(nHead, headDim))
      loop(nHead) { h =>
        val g = h / nRep
        // The bias table of this (token, head). Row e is the relative bias for distance e,
        // taken against the token's relative input, with its sink subtracted. The row past
        // the range is the sink alone, the padding row of the reference.
        val table = new Array[Double](range + 1)
        loop(range) { e =>
          table(e) =
            sumOf(nRelative) { r =>
              layer.attnRelBias(e * nRelative + r).toDouble * rs(t)(h * nRelative + r)
            } - sinks(t)(h)
        }
        table(range) = -sinks(t)(h).toDouble
        val scores = allowed.map { j =>
          val dist = p - storedPositions(j)
          val e    = if dist < range then dist else range
          dot(qs(t), h * headDim, storedKeys(j), g * headDim, headDim) / Math.sqrt(headDim) + table(e)
        }
        // Softmax with the reference's implicit extra zero logit. The maximum is at least
        // zero, and the denominator carries one extra exp(-m).
        val m    = scores.foldLeft(0.0)((top, s) => Math.max(top, s))
        val mass = scores.foldLeft(Math.exp(-m))((total, s) => total + Math.exp(s - m))
        val acc  = new Array[Double](headDim)
        scores.indices.foreach { jj =>
          val weight = Math.exp(scores(jj) - m) / mass
          val j      = allowed(jj)
          loop(headDim) { d => acc(d) += weight * storedValues(j)(g * headDim + d) }
        }
        loop(headDim) { d => token(h * headDim + d) = acc(d).toFloat }
      }
      token
    }

    // The gate scales each channel of the attention output. The output matrix folds the heads
    // back into the width of the layer, and the post-convolution smooths the result.
    val gated = attended.zip(q).map { (token, input) =>
      val gate = Inkling2Ops.matvec(layer.attnGate, nEmbd, nHead * headDim, input)
      val out  = new Array[Float](Sizes.elements(nHead, headDim))
      loop(nHead * headDim) { i => out(i) = token(i) * Inkling2Ops.sigmoid(gate(i)) }
      out
    }
    val cur = gated.map(g => Inkling2Ops.matvec(layer.attnOutput, nHead * headDim, nEmbd, g))
    val (post, afterPost) =
      Inkling2Conv.convolve(cur, layer.attnPostConv, None, headDim, afterV, 2 * nHeadKv * headDim, nConv)
    (post, SlotState(afterPost, storedKeys, storedValues, storedPositions))

  /** Every head of `x`, each `width` floats wide, clipped to `threshold` by its own slice of
    * `scale` when the layer has one.
    */
  private def clipHeads(
      x: Array[Float],
      heads: Int,
      width: Int,
      scale: Option[Array[Float]],
      threshold: Float,
  ): Array[Float] =
    Array.concat(Vector.tabulate(heads) { h =>
      val slice = Arrays.copyOfRange(x, h * width, (h + 1) * width)
      val own   = scale.map(s => Arrays.copyOfRange(s, h * width, (h + 1) * width))
      Inkling2Ops.l2Clip(slice, own, threshold)
    }*)

  /** Every head of `x`, each `width` floats wide, divided by its root mean square. */
  private def normHeads(x: Array[Float], heads: Int, width: Int, eps: Float): Array[Float] =
    Array.concat(Vector.tabulate(heads) { h =>
      Inkling2Ops.rmsNorm(Arrays.copyOfRange(x, h * width, (h + 1) * width), None, eps)
    }*)
