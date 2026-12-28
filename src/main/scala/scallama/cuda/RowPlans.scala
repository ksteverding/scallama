package scallama.cuda

import scallama.backend.{Measuring, Tunable}
import scallama.cuda.RowSharing.{Candidates, Chosen, Way}
import scallama.gguf.GgmlType
import scala.collection.mutable

/** The row choices of one loaded model. Calibration installs the plans before serving.
  * Tune can replace a choice between trials. The scheduler only reads the choices while
  * serving.
  */
private final class RowPlans(throttled: Boolean, adaptive: Option[Adaptive], fixed: Option[Int] = None,
                             tilesFrom: Option[Int] = None, tileWarps: Option[Int] = None,
                             hasTiles: GgmlType => Boolean = Kernels.FewNames.contains):
  import RowPlans.rowsOf

  private type Kind = (GgmlType, Int)
  private val loaded = mutable.HashMap.empty[Kind, Chosen]
  private val sets = mutable.HashMap.empty[Kind, Map[Profile, Chosen]]
  private val atWork = mutable.HashMap.empty[Kind, Set[Int]]
  // A fresh load supplies the baseline for tune. Until one row is
  // tried, a checkpoint of another width must preserve the previous single-row choice.
  private val pending = mutable.HashMap.empty[Kind, Way]
  private val trials = mutable.HashSet.empty[Kind]
  private val changed = mutable.HashSet.empty[Kind]
  // Every calibrated kind has live choices. Only unforced choices can be kept for another run.
  private val persistenceKeys = mutable.HashMap.empty[Kind, Option[String]]

  def sharing: collection.Map[(GgmlType, Int), Chosen] = loaded
  def triedRows(kind: (GgmlType, Int)): Set[Int] = atWork.getOrElse(kind, Set.empty)
  def tuned(tpe: GgmlType, cols: Int, n: Int): Boolean =
    val tried = triedRows(tpe -> cols)
    tried.nonEmpty && RowSharing.Measured.find(_ >= n).exists(tried)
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

  def calibrate(tpe: GgmlType, cols: Int, most: Int, candidates: Candidates, known: Option[Remembered], measuring: Measuring, tried: Boolean, sampleRows: Option[Int] = None)(
      measure: (Seq[Boolean], Map[Boolean, Chosen], Boolean) => Map[Boolean, Chosen],
  ): Unit =
    val kind = (tpe, cols)
    val key = RowSharing.kept(tpe, cols, most)
    // A different grid can change the fastest tile width, so its trial has a record of its own.
    // Choices timed while serving stay under the original key, whatever the load trial used.
    val grid = sampleRows.fold(key)(n => s"$key, $n rows per trial")
    // These suffixes are part of the saved keys. Keep their spelling unchanged.
    def record(rules: Boolean) = grid + (if rules then ", capped singleton" else ", all tried")
    def read(name: String) = known.flatMap(_(name)).flatMap(candidates.read)
    val wanted = if adaptive.isDefined then Seq(true, false) else Seq(throttled)
    val kept = wanted.flatMap { r =>
      read(record(r)).orElse(Option.when(r)(read(grid)).flatten).map(r -> _)
    }.toMap
    val workKey = Option.when(tried && fixed.isEmpty && tilesFrom.isEmpty)(key)
    def install(profiles: Map[Boolean, Chosen], fresh: Boolean): Unit =
      val base = profiles.getOrElse(throttled, profiles.getOrElse(!throttled, RowSharing.byDefault(tpe, cols)))
      val saved = for name <- workKey; store <- known; tune <- RowTune.read(store, name, candidates, base) yield tune
      if profiles.nonEmpty || saved.nonEmpty then
        saved.foreach(tune => atWork(kind) = tune.counts)
        for tune <- saved if fresh && tune.counts(1) do pending(kind) = tune.plan.way(1)
        def plan(burst: Chosen) = saved match
          case Some(tune) if (tune.counts(1) && !fresh) || (tune.legacy && candidates.stableSingleton) =>
            burst.withWay(1, tune.plan.way(1))
          case _ => burst
        val initial = plan(base)
        loaded(kind) = saved.fold(initial)(_.plan.withWay(1, initial.way(1)))
        if adaptive.isDefined then
          def profile(rules: Boolean) = if profiles.size == 2 then plan(profiles(rules)) else loaded(kind)
          sets(kind) = Map(Profile.Rules -> profile(true), Profile.Measured -> profile(false))
        if wanted.forall(profiles.contains) && (fresh || measuring != Measuring.Anew) then persistenceKeys(kind) = workKey

    // A disturbed trial leaves the saved choice in use. One available profile serves both ways.
    install(kept, fresh = false)
    val anew = measuring == Measuring.Anew
    val stood = if anew then Map.empty[Boolean, Chosen] else kept
    if measuring.everything || stood.size != wanted.size || stood.get(true).exists(candidates.needsSingleton) then
      val made = measure(wanted, stood, measuring == Measuring.ForReport)
      for r <- wanted if !stood.get(r).contains(made(r)); store <- known do store(record(r)) = made(r).written
      install(made, fresh = anew)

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
      a.comparing(comparable, atWork.values.flatten.toSet, basis, singletonDiffers = differ(1))

  def tunables(choices: (GgmlType, Int) => Candidates, timed: Kind => Seq[(Way, Int, Double)]): Seq[Tunable] =
    if fixed.nonEmpty || tilesFrom.nonEmpty then Seq.empty
    else
      for
        kind @ (tpe, cols) <- persistenceKeys.keys.toSeq.sortBy((tpe, cols) => (tpe.toString, cols))
        chosen = loaded(kind)
        inputs <- RowSharing.Measured
      yield
        val bursts = timed(kind).collect { case (way, `inputs`, seconds) => way -> seconds }.toMap
        val worth  = choices(tpe, cols).tuneWays(inputs).appended(chosen.way(inputs)).distinct.filter { way =>
          way == chosen.way(inputs) || bursts.get(way).forall(_ <= bursts.values.min * RowSharing.WorthTrying)
        }
        Tunable(rowsOf(tpe, cols), inputs, worth.map(_.said), chosen.way(inputs).said)

  def takeNamed(what: String, inputs: Int, way: String, trial: Boolean)(choices: (GgmlType, Int) => Candidates): Boolean =
    persistenceKeys.keysIterator.find((tpe, cols) => rowsOf(tpe, cols) == what).exists { (tpe, cols) =>
      choices(tpe, cols).ways(inputs).find(_.said == way).exists(take(tpe, cols, inputs, _, trial))
    }

  /** Pinning a tile also prevents the launcher from widening it on a small grid. */
  private def computing(kind: Kind, inputs: Int) =
    val pinned = loaded(kind).way(inputs) match
      case Way.Tiles(_) => triedRows(kind)(inputs)
      case _ => false
    (loaded(kind).byInputs.toSeq, sets.get(kind).map(_.view.mapValues(_.byInputs.toSeq).toMap), pinned)

  /** Takes `way` and returns whether a pass can now compute differently than before. It
    * compares what is stored for `kind` before and after, so that nothing has to be predicted.
    */
  def take(tpe: GgmlType, cols: Int, inputs: Int, way: Way, trial: Boolean = false): Boolean =
    require(RowSharing.Measured.contains(inputs), s"no tunable row product for $inputs rows")
    val kind = (tpe, cols)
    val before = computing(kind, inputs)
    loaded(kind) = loaded(kind).withWay(inputs, way)
    changed += kind
    if inputs == 1 then
      pending.remove(kind): Unit
      if trial then trials += kind
    atWork(kind) = if inputs == 1 && trial then triedRows(kind) - inputs else triedRows(kind) + inputs
    if !trial && (inputs == 1 || adaptive.exists(_.profiles.contains(inputs))) then
      sets.get(kind).foreach(both => sets(kind) = both.view.mapValues(_.withWay(inputs, way)).toMap)
    computing(kind, inputs) != before

  def keepTaken(remembered: Option[Remembered]): Unit =
    for kind <- changed; store <- remembered; key <- persistenceKeys(kind) do
      val plan = pending.get(kind).fold(loaded(kind))(loaded(kind).withWay(1, _))
      RowTune.keep(store, key, plan, triedRows(kind))
    changed.clear()
    trials.clear()

  /** Only work under the unrestricted single-row choice can clear a power result. A forced
    * or explicitly tuned layout is also an observation under a particular choice.
    */
  def restrictedPass(stable: Boolean): Boolean =
    fixed.nonEmpty || tilesFrom.exists(_ <= 1) || trials.nonEmpty || atWork.values.exists(_(1)) ||
      (!stable && adaptive.flatMap(_.profileFor(1)).fold(throttled)(_ == Profile.Rules))

  def singletonReport(stable: Boolean): String =
    val tuned = atWork.values.count(_(1))
    val choice = if fixed.isDefined || tilesFrom.exists(_ <= 1) then "row override"
      else if tuned > 0 && tuned == loaded.size then "as tuned"
      else if stable then "wide (stable arithmetic)"
      else adaptive.flatMap(_.singletonReport).getOrElse(if throttled then "capped" else "wide")
    val partial = if tuned > 0 && tuned < loaded.size then ", with tuned choices where tried" else ""
    s"one unseeded request: $choice$partial"

private object RowPlans:
  /** Weights of a format and width, named in words. */
  def rowsOf(tpe: GgmlType, cols: Int): String = s"rows of $cols $tpe weights"
