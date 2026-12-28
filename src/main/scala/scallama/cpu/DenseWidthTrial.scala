package scallama.cpu

import scallama.median
import scallama.gguf.TensorInfo

/** Sample complete weight rows at their actual input width. Every team uses the same parts
  * of each projection, including the corresponding prepared blocks. Where the matrix
  * permits, leave enough output rows for at least two claims per worker.
  */
private[cpu] final class DenseWidthTrial(kinds: Vector[Vector[Seq[TensorInfo]]], prepared: Map[TensorInfo, TensorInfo], bytes: Long, wave: Int):
  private case class Stripe(weight: TensorInfo, preparedWeight: Option[TensorInfo], scale: Double)

  private val rounds = Vector.tabulate(3) { round =>
    kinds.flatMap { group =>
      val layer = group(round * (group.size - 1) / 2)
      layer.map { t =>
        // One layer out of four already gives a short sample at full team occupancy.
        val rows = if group.size >= 4 then t.rows else Math.ceilDiv(t.rows, 4).max(2 * wave).min(t.rows)
        val start = round * ((t.rows - rows) / 2)
        def slice(w: TensorInfo) = if rows == w.rows then w else
          val rowBytes = w.data.byteSize() / w.rows
          w.copy(shape = IArray(rows, w.cols), data = w.data.asSlice(start * rowBytes, rows * rowBytes))
        Stripe(slice(t), prepared.get(t).map(slice), group.size.toDouble * t.rows / rows)
      }
    }
  }
  val copies = rounds.flatten.flatMap(s => s.preparedWeight.map(s.weight -> _)).toMap

  /** Include warmup in the elapsed budget. Only complete samples yield a service time. */
  def measure(limit: Double)(pass: (TensorInfo, () => Boolean) => Double): Option[DenseWidthTrial.Time] =
    val work = rounds.head +: rounds
    val sums = Array.fill(work.size)(0.0)
    DenseWidthTrial.bounded(work.indices.iterator.flatMap(i => work(i).iterator.map(i -> _)), limit) { case ((i, stripe), running) =>
      sums(i) += pass(stripe.weight, running) * stripe.scale
    }.map(elapsed => DenseWidthTrial.Time(sums.tail.toVector.median / bytes, elapsed))

private[cpu] object DenseWidthTrial:
  case class Time(cost: Double, elapsed: Double)
  val Multiple = 3
  // Workers check the same deadline before each claim. When the deadline expires, only
  // the claim already in progress on each worker can finish. A partial product never enters a curve.
  def bounded[A](work: Iterator[A], limit: Double, clock: () => Long = System.nanoTime)(run: (A, () => Boolean) => Unit): Option[Double] =
    val start = clock()
    def elapsed = (clock() - start).max(1L).toDouble
    val running = () => elapsed < limit
    work.takeWhile(_ => running()).foreach(run(_, running))
    val spent = elapsed
    Option.when(spent < limit)(spent)
