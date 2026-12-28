package scallama.model.inkling2

import scallama.{dot, loop, sumOf}

/** The pointwise arithmetic of the inkling2 loop family. It has the normalization, the clip,
  * the position-dependent scale and the gated activation that its layers are made of, plus
  * the small matrix–vector product that follows a ggml weight. Every function here is pure:
  * it reads its arguments, writes only the array it returns, and accumulates in double
  * precision. In this way a long vector loses nothing to rounding before it is rounded once
  * at the end.
  */
object Inkling2Ops:

  /** Divides `x` by its root mean square, with `eps` added to the mean square inside the
    * root, and then applies the channel weights of the layer:
    * y(i) = x(i) · w(i) / sqrt(mean(x²) + eps). One reciprocal is taken per call, and the
    * rest of the vector is only multiplied.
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

  /** Multiplies `x` channel by channel by `scale` if the model has one, and then shrinks it
    * onto its threshold: y = x·s · (threshold / max(‖x·s‖, threshold)). The ratio is at most
    * 1, so a scaled vector already inside the threshold is passed through, and a longer one
    * is only ever shortened.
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
    * At a position inside the floor, (position + 1) / floor is at most 1 and is treated as 1,
    * so the scale adds nothing. Past the floor the scale grows logarithmically with the
    * distance.
    */
  def tau(position: Int, floor: Int, alpha: Float): Float =
    val reached = (position + 1).toDouble / floor
    (1.0 + alpha.toDouble * Math.log(Math.max(1.0, reached))).toFloat

  /** 1 / (1 + e⁻ˣ), taken in double precision and rounded once. */
  def sigmoid(x: Float): Float =
    (1.0 / (1.0 + Math.exp(-x.toDouble))).toFloat

  /** Returns `cap · tanh(x / cap)`. This squeezes `x` into (−cap, cap), and stays close to
    * `x` while `x` is small against the cap.
    */
  def softcap(x: Float, cap: Float): Float =
    (cap.toDouble * Math.tanh(x.toDouble / cap)).toFloat

  /** The family's gated activation. It multiplies three values: the soft-capped gate, the
    * gate passed through a sigmoid, and the soft-capped up value. A gate of zero closes the
    * channel whatever the up value is.
    */
  def situ(gate: Float, up: Float, beta: Float, linearBeta: Float): Float =
    softcap(gate, beta) * sigmoid(gate) * softcap(up, linearBeta)

  /** Multiplies the vector `x` by `w`, read from `offset` as a ggml `{nIn, nOut}` matrix
    * with `nIn` fastest: out(o) = Σᵢ w(offset + o·nIn + i) · x(i). The sums use `dot`'s
    * four-way accumulations, with one row of the weight per call.
    *
    * The reference has a limit: it accumulates the router (`ffn_gate_inp`) and the
    * output-head products in float32 and rounds each sum once. These sums run in double
    * precision and round once at the end. On a near tie between two experts, or between two
    * tokens, the reference and this code can pick differently.
    */
  def matvec(w: Array[Float], nIn: Int, nOut: Int, x: Array[Float], offset: Int = 0): Array[Float] =
    val out = new Array[Float](nOut)
    loop(nOut) { o => out(o) = dot(w, offset + o * nIn, x, 0, nIn).toFloat }
    out
