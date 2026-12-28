package scallama.cuda

import RowSharing.{Candidates, Chosen, Way}

/** Earlier builds wrote the full plan, even for rows they never tried. Their stable
  * reduction used the single-row choice from it. New records name just the rows to apply.
  */
private final case class RowTune(plan: Chosen, counts: Set[Int], legacy: Boolean = false)

private object RowTune:
  // Both readers and writers must keep these key suffixes and the marker byte for byte.
  private val Serving = ", at work"
  private val Marker = "by-row"

  private def counts(text: String): Set[Int] = text.split(' ').flatMap(_.toIntOption).toSet

  def read(store: Remembered, key: String, candidates: Candidates, baseline: Chosen): Option[RowTune] =
    val work = key + Serving
    val forRows = store(work + " for")
    def legacy = store(work).flatMap(candidates.read).map(RowTune(_, forRows.fold(RowSharing.AtWork.toSet)(counts), legacy = true))
    store(work + ", by row").flatMap(_.split(":", -1) match
      case Array(ns, ws, "selected") =>
        val numbers = ns.split(' ').filter(_.nonEmpty).toSeq
        val names = ws.split(' ').filter(_.nonEmpty).toSeq
        val choices = numbers.zip(names).flatMap { (number, name) =>
          for n <- number.toIntOption if RowSharing.Measured.contains(n); way <- Way.read(name) yield n -> way
        }.toMap
        val current = Option.when(choices.size == numbers.size && choices.size == names.size) {
          choices.foldLeft(baseline)((plan, row) => plan.withWay(row(0), row(1)))
        }.flatMap(plan => candidates.read(plan.written)).map(RowTune(_, choices.keySet))
        if forRows.exists(_.split(' ').contains(Marker)) then current else legacy.orElse(current)
      case Array(ns, ws) =>
        val current = candidates.read(ws).map(RowTune(_, counts(ns)))
        if store.follows(work, work + ", by row") then legacy.orElse(current) else current
      case _ => None
    ).orElse(legacy)

  def keep(store: Remembered, key: String, plan: Chosen, rows: Set[Int]): Unit =
    val work = key + Serving
    val ordered = rows.toSeq.sorted
    if rows.nonEmpty || store(work).isDefined || store(work + ", by row").isDefined then
      val selected = ordered.mkString(" ") + ":" + ordered.map(plan.way(_).written).mkString(" ") + ":selected"
      // Main ignores counts that are not numbers and rewrites this field on every retune,
      // even when exactly the same ways win. Its choices must stay readable.
      val marker = store(work).map { _ =>
        val previous = store(work + " for").fold(RowSharing.AtWork.toSet)(counts)
        work + " for" -> (previous.toSeq.sorted.map(_.toString) :+ Marker).mkString(" ")
      }
      store.updateAll(Seq(work + ", by row" -> selected) ++ marker)
