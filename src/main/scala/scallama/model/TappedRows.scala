package scallama.model

import scallama.backend.Backend

/** What DFlash2's input projection makes of the target layers it reads, for the rows of a pass.
  * The projection takes a row of all these layers side by side. Here each layer is multiplied by
  * its own columns as soon as the pass has it, and the products are added. That keeps one row of the
  * model's width for a row of the target, where the layers themselves would be one row each.
  *
  * It works inside the target's pass (`LayerReader`).
  *
  * @param most  the most rows of a pass
  * @param batch how many rows it multiplies at a time
  */
private[model] final class TappedRows[B <: Backend & Singleton](val backend: B, dim: Int, most: Int, batch: Int):
  import backend.{Buf, Weight}
  require(most > 0 && batch > 0)
  private val sums  = Vector.fill(TappedRows.batches(most, batch))(backend.allocRows(batch, dim))
  private val input = backend.allocRows(batch, dim)
  private val share = backend.allocRows(batch, dim)
  // Rows of the pass that `add` saw last. A pass that is repeated sets the same number again.
  private var passed = 0

  /** Adds the product of `columns` and `x`, which holds the `rows` rows of a pass as one of the
    * layers left them. The first of these layers (`begins`) replaces the rows of the pass before.
    */
  def add(columns: Weight, begins: Boolean, x: Buf, rows: Int): Unit =
    require(rows <= most, s"a pass of $rows rows, with room for $most")
    passed = rows
    for (sum, i) <- sums.zipWithIndex do
      val at = i * batch
      val n  = (rows - at).min(batch)
      if n > 0 then
        backend.matmul(from(x, at, n), n)(columns -> (if begins then sum else share))
        if !begins then backend.add(sum, share, n * dim)

  /** A buffer that starts with row `at` of `x`: a part of `x`, or a copy where a backend cannot name one. */
  private def from(x: Buf, at: Int, n: Int): Buf =
    if at == 0 then x
    else backend.within(x, at * dim, n * dim).getOrElse {
      backend.copy(x, at * dim, input, 0, n * dim)
      input
    }

  /** Copies `n` rows of the pass, from its row `at` on, to the start of `to`. */
  def copy(at: Int, n: Int, to: Buf): Unit =
    require(at >= 0 && at + n <= passed, s"rows $at until ${at + n} of a pass of $passed")
    for (sum, i) <- sums.zipWithIndex do
      val start = i * batch
      val from  = at.max(start)
      val until = (at + n).min(start + batch)
      if from < until then backend.copy(sum, (from - start) * dim, to, (from - at) * dim, (until - from) * dim)

private[model] object TappedRows:
  private def batches(most: Int, batch: Int): Int = Math.ceilDiv(most, batch)
