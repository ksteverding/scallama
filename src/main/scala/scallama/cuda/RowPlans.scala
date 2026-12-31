package scallama.cuda

import scallama.backend.MeasureMode
import scallama.cuda.RowSharing.{Candidates, Chosen, Way}
import scallama.gguf.GgmlType
import scala.collection.mutable

/** The row choices of one loaded model. Calibration installs the plans before serving. */
private final class RowPlans(throttled: Boolean, adaptive: Option[Adaptive], fixed: Option[Int] = None,
                             tilesFrom: Option[Int] = None, tileWarps: Option[Int] = None,
                             hasTiles: GgmlType => Boolean = Kernels.FewNames.contains):
  private type Kind = (GgmlType, Int)
  private val loaded = mutable.HashMap.empty[Kind, Chosen]
  private val sets = mutable.HashMap.empty[Kind, Map[Profile, Chosen]]

  def sharing: collection.Map[(GgmlType, Int), Chosen] = loaded
  def chosen(tpe: GgmlType, cols: Int): Chosen = loaded.getOrElseUpdate((tpe, cols), RowSharing.byDefault(tpe, cols))

  /** Independent rows use the single-row reduction even in a batch, and they ignore a tile override. */
  def way(tpe: GgmlType, cols: Int, n: Int, independent: Boolean, canonicalQ4: Boolean): Way =
    val inputs = if independent then 1 else n
    // A format with a few-row kernel requests tiles even on targets where the launcher falls back to one warp.
    if !independent && tilesFrom.exists(_ <= n) && hasTiles(tpe) && !(n == 1 && canonicalQ4) then
      Way.Tiles(Math.min(tileWarps.getOrElse(RowSharing.TileWarps.last), RowSharing.tileCandidates(cols).last))
    else
      val selected = fixed.map(Way.Rows(_)).getOrElse {
        adaptive.flatMap(_.profileFor(inputs)).flatMap(p => sets.get((tpe, cols)).flatMap(_.get(p))).getOrElse(chosen(tpe, cols)).way(inputs)
      }
      selected match
        case w @ (Way.Rows(_) | Way.Groups(_)) => w
        case _ if independent                  => Way.Rows(1)
        case other                             => other

  def calibrate(tpe: GgmlType, cols: Int, most: Int, candidates: Candidates, known: Option[MeasureStore], measuring: MeasureMode, sampleRows: Option[Int] = None)(
      measure: (Seq[Boolean], Map[Boolean, Chosen], Boolean) => Map[Boolean, Chosen],
  ): Unit =
    val kind = (tpe, cols)
    val key = RowSharing.kept(tpe, cols, most)
    // A different grid can change the fastest tile width, so its trial has a record of its own.
    val grid = sampleRows.fold(key)(n => s"$key, $n rows per trial")
    // These suffixes are part of the saved keys. Keep their spelling unchanged.
    def record(rules: Boolean) = grid + (if rules then ", capped singleton" else ", all tried")
    def read(name: String) = known.flatMap(_(name)).flatMap(candidates.read)
    val wanted = if adaptive.isDefined then Seq(true, false) else Seq(throttled)
    val kept = wanted.flatMap { r =>
      read(record(r)).orElse(Option.when(r)(read(grid)).flatten).map(r -> _)
    }.toMap
    def install(profiles: Map[Boolean, Chosen]): Unit =
      if profiles.nonEmpty then
        val base = profiles.getOrElse(throttled, profiles(!throttled))
        loaded(kind) = base
        if adaptive.isDefined then
          sets(kind) = Map(Profile.Rules -> profiles.getOrElse(true, base), Profile.Measured -> profiles.getOrElse(false, base))

    // A disturbed trial leaves the saved choice in use. One available profile serves both ways.
    install(kept)
    if measuring == MeasureMode.ForReport || kept.size != wanted.size || kept.get(true).exists(candidates.needsSingleton) then
      val made = measure(wanted, kept, measuring == MeasureMode.ForReport)
      for r <- wanted if !kept.get(r).contains(made(r)); store <- known do store(record(r)) = made(r).written
      install(made)

  /** The choices that both sets have installed for every calibrated kind, sorted by format,
    * width and profile.
    */
  def choicesWritten: Seq[String] =
    for
      ((tpe, cols), of) <- sets.toSeq.sortBy((kind, _) => (kind(0).toString, kind(1)))
      (profile, chosen) <- of.toSeq.sortBy((profile, _) => profile.written)
    yield s"$tpe $cols ${profile.written} ${chosen.written}"

  def compare(halfFrom: Iterable[Int], basis: String): Unit =
    for a <- adaptive do
      def differ(n: Int) = sets.values.exists(of => of(Profile.Rules).way(n) != of(Profile.Measured).way(n)) ||
        halfFrom.exists(from => (n >= RowSharing.TilesFrom) != (n >= from))
      val comparable = Comparing.Keys.filter(k => (2 to k).exists(n => Comparing.key(n).contains(k) && differ(n))).toSet
      a.comparing(comparable, basis, singletonDiffers = differ(1))

  /** Only work under the unrestricted single-row choice can clear a power result. */
  def restrictedPass(stable: Boolean): Boolean =
    fixed.nonEmpty || tilesFrom.exists(_ <= 1) || (!stable && adaptive.flatMap(_.profileFor(1)).fold(throttled)(_ == Profile.Rules))

  def singletonReport(stable: Boolean): String =
    val choice = if fixed.isDefined || tilesFrom.exists(_ <= 1) then "row override"
      else if stable then "wide (stable arithmetic)"
      else adaptive.flatMap(_.singletonReport).getOrElse(if throttled then "capped" else "wide")
    s"one unseeded request: $choice"

private object RowPlans:
  /** Weights of a format and width, named in words. */
  def rowsOf(tpe: GgmlType, cols: Int): String = s"rows of $cols $tpe weights"
