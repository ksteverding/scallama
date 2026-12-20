package scallama.model.inkling2

import scallama.{dot, loop, sumOf}

/** The pointwise arithmetic of the inkling2 loop family: the normalization, the clip, the
  * position-dependent scale and the gated activation its layers are made of, and the small
  * matrix–vector product that follows a ggml weight. Every function here is pure: it reads
  * its arguments, writes only the array it returns, and accumulates in double precision, so
  * that a long vector loses nothing to rounding before it is rounded once at the end.
  */
object Inkling2Ops:

  /** `x` divided by its root mean square, with `eps` added to the mean square inside the
    * root, and the channel weights of the layer applied afterwards:
    * y(i) = x(i) · w(i) / sqrt(mean(x²) + eps). One reciprocal is taken per call, the rest
    * of the vector is only multiplied.
    */
  def rmsNorm(x: Array[Float], weight: Option[Array[Float]], eps: Float): Array[Float] =
    val squares = sumOf(x.length)(i => x(i).toDouble * x(i))
    val inv     = 1.0 / Math.sqrt(squares / x.length + eps)
    val out     = new Array[Float](x.length)
    weight match
      case Some(w) =>
        loop(x.length) { i => out(i) = (x(i).toDouble * inv * w(i)).toFloat }
      case None =>
        loop(x.length) { i => out(i) = (x(i).toDouble * inv).toFloat }
    out

  /** `x`, first multiplied channel by channel by `scale` if the model has one, then shrunk
    * onto its threshold: y = x·s · (threshold / max(‖x·s‖, threshold)). The ratio is at most
    * 1, so a vector already inside the threshold is passed through and a longer one is only
    * ever shortened.
    */
  def l2Clip(x: Array[Float], scale: Option[Array[Float]], threshold: Float): Array[Float] =
    val scaled = scale match
      case Some(s) =>
        val z = new Array[Float](x.length)
        loop(x.length) { i => z(i) = x(i) * s(i) }
        z
      case None =>
        x
    val squares = sumOf(scaled.length)(i => scaled(i).toDouble * scaled(i))
    val shrink  = threshold / Math.max(Math.sqrt(squares), threshold.toDouble)
    val out     = new Array[Float](scaled.length)
    loop(scaled.length) { i => out(i) = (scaled(i).toDouble * shrink).toFloat }
    out

  /** The position-dependent scale of the family: 1 + alpha·log(max(1, (position + 1) / floor)).
    * A position inside the floor counts as one floor reached and scales nothing; past the
    * floor the scale grows logarithmically with the distance.
    */
  def tau(position: Int, floor: Int, alpha: Float): Float =
    val reached = (position + 1).toDouble / floor
    (1.0 + alpha.toDouble * Math.log(Math.max(1.0, reached))).toFloat

  /** 1 / (1 + e⁻ˣ), taken in double precision and rounded once. */
  def sigmoid(x: Float): Float =
    (1.0 / (1.0 + Math.exp(-x.toDouble))).toFloat

  /** `cap · tanh(x / cap)`: `x` squeezed into (−cap, cap), and close to `x` while it is
    * small against the cap.
    */
  def softcap(x: Float, cap: Float): Float =
    (cap.toDouble * Math.tanh(x.toDouble / cap)).toFloat

  /** The family's gated activation: the gate, soft-capped and squashed by a sigmoid, times
    * the up value, soft-capped. A gate of zero closes the channel whatever the up value is.
    */
  def situ(gate: Float, up: Float, beta: Float, linearBeta: Float): Float =
    softcap(gate, beta) * sigmoid(gate) * softcap(up, linearBeta)

  /** `w`, read from `offset` as a ggml `{nIn, nOut}` matrix with `nIn` fastest, times the
    * vector `x`: out(o) = Σᵢ w(offset + o·nIn + i) · x(i). The sums are `dot`'s four-way
    * accumulations, one row of the weight per call.
    *
    * A limit of the oracle: the reference accumulates the router (`ffn_gate_inp`) and the
    * output-head products in float32 and rounds each sum once, while these sums run in
    * double precision and round once at the end; on a near tie between two experts, or two
    * tokens, the two can pick differently.
    */
  def matvec(w: Array[Float], nIn: Int, nOut: Int, x: Array[Float], offset: Int = 0): Array[Float] =
    val out = new Array[Float](nOut)
    loop(nOut) { o => out(o) = dot(w, offset + o * nIn, x, 0, nIn).toFloat }
    out
