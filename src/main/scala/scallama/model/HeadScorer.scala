package scallama.model

import scallama.backend.Activation

/** The end of a decision head, computed on the host because it is small.
  *
  * It applies a norm with a mean and biases, a projection, GELU, and a final projection to one
  * value.
  *
  * @param read the values of a tensor by its name
  */
private[model] final class HeadScorer(read: String => Array[Float], dim: Int, eps: Float):
  private val (gain, shift)      = (read("cls.norm.weight"), read("cls.norm.bias"))
  private val (inner, innerBias) = (read("cls.weight"), read("cls.bias"))
  private val (last, lastBias)   = (read("cls.output.weight"), read("cls.output.bias")(0))

  /** The score of the state at `at` in `states`. */
  def score(states: Array[Float], at: Int): Double =
    val mean     = scallama.sumOf(dim)(i => states(at + i).toDouble) / dim
    val variance = scallama.sumOf(dim)(i => (states(at + i) - mean) * (states(at + i) - mean)) / dim
    val scale    = 1.0 / Math.sqrt(variance + eps)
    val normed   = Array.tabulate(dim)(i => (states(at + i) - mean) * scale * gain(i) + shift(i))
    scallama.sumOf(dim) { r =>
      val v = scallama.sumOf(dim)(c => inner(r * dim + c) * normed(c)) + innerBias(r)
      Activation.geluErf(v) * last(r)
    } + lastBias
