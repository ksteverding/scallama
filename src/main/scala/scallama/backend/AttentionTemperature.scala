package scallama.backend

import scallama.*

/** The factor a model applies to a query by its position (Mistral 3):
  * `1 + scale * ln(1 + floor(position / originalContext))`.
  * It acts on the rotated query alone, so cached keys do not depend on it and may be moved or
  * shared.
  */
final case class AttentionTemperature(scale: Float, originalContext: Int):
  require(scale.isFinite && scale > 0f, s"the scale of the attention temperature must be finite and positive, got $scale")
  require(originalContext > 0, s"the attention temperature needs a positive original context, got $originalContext")

  def at(position: Int): Float = (1.0 + scale * Math.log1p((position / originalContext).toDouble)).toFloat

  /** Whether a row of `span` lies past the original context: before its end the factor is one. */
  def changes(span: Span): Boolean = span.pos0 + span.n > originalContext

  /** Multiplies the rows of `span` in `x`, `width` wide, by the factor of their positions. */
  private[backend] def scaleRows(x: Array[Float], span: Span, width: Int): Unit =
    loop(span.n) { t =>
      val factor = at(span.pos0 + t)
      val row    = (span.row0 + t) * width
      loop(width)(i => x(row + i) *= factor)
    }
