package scallama

import scala.util.Sorting

// Counted loops and reductions for numeric code.
//
// These are inline methods with inline function parameters. At every use the compiler copies
// the loop and the body into place. So `loop(n)(i => out(i) = a(i) + b(i))` becomes the while
// loop one would write by hand, with no closure object, no boxing of the index and no virtual
// call. The inner loops of the engine can therefore say what they do without paying for it.

/** Runs `body` for `i` from 0 until `n`. */
inline def loop(n: Int)(inline body: Int => Unit): Unit =
  var i = 0
  while i < n do
    body(i)
    i += 1

/** Runs `body` for `i` from `from` until `until` in steps of `step`. */
inline def loop(from: Int, until: Int, step: Int)(inline body: Int => Unit): Unit =
  require(step > 0, "an ascending loop needs a positive step")
  var i = from.toLong
  while i < until do
    body(i.toInt)
    i += step

/** The sum of `term(i)` for `i` from 0 until `n`, accumulated in double precision. */
inline def sumOf(n: Int)(inline term: Int => Double): Double =
  var total = 0.0
  var i     = 0
  while i < n do
    total += term(i)
    i += 1
  total

/** The inner product of `n` values of `a` from `aAt` on and of `b` from `bAt` on, in double
  * precision. The code keeps four sums side by side, so the processor need not wait for one
  * addition before it begins the next. This is the inner loop of what a model computes on
  * the host.
  */
def dot(a: Array[Float], aAt: Int, b: Array[Float], bAt: Int, n: Int): Double =
  var s0 = 0.0
  var s1 = 0.0
  var s2 = 0.0
  var s3 = 0.0
  var i  = 0
  while i + 3 < n do
    s0 += a(aAt + i).toDouble * b(bAt + i)
    s1 += a(aAt + i + 1).toDouble * b(bAt + i + 1)
    s2 += a(aAt + i + 2).toDouble * b(bAt + i + 2)
    s3 += a(aAt + i + 3).toDouble * b(bAt + i + 3)
    i += 4
  while i < n do
    s0 += a(aAt + i).toDouble * b(bAt + i)
    i += 1
  (s0 + s1) + (s2 + s3)

/** Divides the `n` values of `row` from `at` on by their root mean square, with `eps` added
  * under the root. This is a normalization without a gain. The squares are summed as `dot`
  * sums them, and the scale is rounded to single precision once, which a device can do to the
  * last bit (`table_rows_norm` in table.cu).
  */
def unitRms(row: Array[Float], at: Int, n: Int, eps: Float): Unit =
  val scale = (1.0 / Math.sqrt(dot(row, at, row, at, n) / n + eps)).toFloat
  loop(n)(i => row(at + i) *= scale)

/** How many `i` from 0 until `n` pass `test`. */
inline def countOf(n: Int)(inline test: Int => Boolean): Int =
  var count = 0
  loop(n)(i => if test(i) then count += 1)
  count

/** The index below `n` with the largest `value(i)`, the first among equals; -1 if `n` is 0. */
inline def argMax(n: Int)(inline value: Int => Float): Int =
  if n <= 0 then -1
  else
    var best = 0
    var top  = value(0)
    var i    = 1
    while i < n do
      val v = value(i)
      if v > top then
        best = i
        top = v
      i += 1
    best

/** The index of the largest of `xs`, the first among equals; -1 if there is none. This method
  * exists for the long arrays: its loop is then never inlined into the middle of an expression,
  * where the JVM could not compile it while it runs (see docs/style.md).
  */
def argMax(xs: Array[Float]): Int = argMax(xs.length)(xs(_))

/** The largest few values of a vector and where they are in it. The values are in descending
  * order, and the earlier index comes first among equal values.
  */
sealed case class Top(indices: Array[Int], values: Array[Float]):
  private[scallama] def complete: Boolean = true

object Top:
  /** Recovery found fewer non-NaN candidates than the batch requested. A row of the batch may need fewer candidates. */
  private[scallama] def incomplete(prefix: Top): Top =
    new Top(prefix.indices, prefix.values):
      override private[scallama] def complete: Boolean = false

  /** The `k` largest of `xs`. */
  def of(xs: Array[Float], k: Int): Top =
    val at = topIndices(xs, k)
    Top(at, at.map(xs(_)))

  /** The `k` largest of `values`, which come in any order; `places` holds the position of each value. */
  def ordered(places: Array[Int], values: Array[Float], k: Int): Top =
    val order = foremost(places.length, k) { (a, b) =>
      val x = values(a)
      val y = values(b)
      if y.isNaN then !x.isNaN || places(a) < places(b)
      else x > y || (x == y && places(a) < places(b))
    }
    Top(order.map(places), order.map(values))

/** Indices of the `k` largest values, with NaNs last and the earlier index first among equals. */
def topIndices(xs: Array[Float], k: Int): Array[Int] =
  foremost(xs.length, k)((a, b) => xs(a) > xs(b) || (xs(b).isNaN && !xs(a).isNaN))

private[scallama] def topIndices(xs: Array[Double], k: Int): Array[Int] =
  foremost(xs.length, k)((a, b) => xs(a) > xs(b) || (xs(b).isNaN && !xs(a).isNaN))

/** The first `k` of `n` things, as their indices. The order is the one in which `before(a, b)`
  * says that `a` comes before `b`; when it puts two things in no order, the one with the
  * smaller index is first. A shortlist scans a large vocabulary cheaply when few values can
  * displace its tail. For wide selections, a stable sort preserves the same order in
  * O(n log n), including ties at the cutoff.
  */
private inline def foremost(n: Int, k: Int)(inline before: (Int, Int) => Boolean): Array[Int] =
  val count = Math.clamp(k, 0, n)
  if count > 64 && count.toLong * count > n then
    val indices = Array.range(0, n)
    Sorting.stableSort(indices, (a: Int, b: Int) => before(a, b))
    if count == n then indices else indices.take(count)
  else
    val best = new Array[Int](count)
    var held = 0
    if count > 0 then loop(n) { i =>
      if held < count || before(i, best(held - 1)) then
        var at = Math.min(held, count - 1)
        while at > 0 && before(i, best(at - 1)) do
          best(at) = best(at - 1)
          at -= 1
        best(at) = i
        held = Math.min(held + 1, count)
    }
    best
