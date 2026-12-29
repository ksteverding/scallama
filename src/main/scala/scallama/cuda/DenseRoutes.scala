package scallama.cuda

import scallama.backend.TrialReading

/** Saves two decisions about which device multiplies a layer: the one for a pass of a single row,
  * and the measured one for batches. They are kept together in one record.
  */
private[cuda] final class DenseRoutes(kept: Kept, key: String, layers: Int, rows: Int, again: Boolean):
  final case class Plan(prefetch: Vector[Int], stream: Set[Int])
  private val record = ExpertHistory.Record(kept, "dense-routes", key, layers + rows)

  def read(): Option[Plan] = Option.unless(again)(record.read()).flatten.flatMap { in =>
    val bits = Vector.fill(layers + rows)(in.get())
    Option.when(bits.forall(b => b == 0 || b == 1)) {
      Plan((0 until layers).filter(bits(_) == 1).toVector, (1 to rows).filter(n => bits(layers + n - 1) == 1).toSet)
    }
  }

  def save(prefetch: TrialReading.Result[Vector[Int]], stream: Int => Boolean): Unit = if prefetch.keep then record.write { out =>
    val on = prefetch.value.toSet
    (0 until layers).foreach(i => out.put(if on(i) then 1.toByte else 0.toByte): Unit)
    (1 to rows).foreach(i => out.put(if stream(i) then 1.toByte else 0.toByte): Unit)
  }

private[cuda] object DenseRoutes:
  def finished(check: Option[DenseOverlap.Check]): Boolean = check.exists(c => c.complete && !c.disturbed)
