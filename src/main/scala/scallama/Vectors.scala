package scallama

import scala.annotation.tailrec

// Functions over vectors that lie somewhere in larger arrays, for the parts of a model that
// are computed on the host. `dot` is with the loops it is made of. Each function is a small
// method of its own, which is how its loop comes to be compiled (see docs/style.md on loops
// inside expressions).

/** Turns scores into fractions that add up to one, in place. */
def softmax(scores: Array[Double]): Unit =
  // The encoder does this for every query. Keep both reductions on primitive doubles.
  @tailrec def maximum(i: Int, top: Double): Double =
    if i == scores.length then top
    else maximum(i + 1, if scores(i) > top then scores(i) else top)
  val most = maximum(1, scores.head)
  val all = sumOf(scores.length) { j =>
    val x = Math.exp(scores(j) - most)
    scores(j) = x
    x
  }
  loop(scores.length)(j => scores(j) /= all)

/** `to += share · from`, for `n` values. */
def addScaled(from: Array[Float], fromAt: Int, share: Double, to: Array[Float], toAt: Int, n: Int): Unit =
  loop(n)(d => to(toAt + d) += (share * from(fromAt + d)).toFloat)
