package scallama.cuda

import scallama.Comparison

/** The two sets of choices for the products of a few rows, between which the engine chooses
  * while serving (`Adaptive`).
  */
private enum Profile:
  /** The rules for a card that its power limit throttles: for one to three input rows at
    * most two warps on a weight row, from four on tiles where there are tiles
    * (`RowSharing.MostWhenThrottled`, `RowSharing.TilesFrom`). Heat also caps one unseeded
    * row. Stable single-row arithmetic keeps its unrestricted set of choices.
    */
  case Rules

  /** What the measurement at load found when it tried every way. */
  case Measured

  def other: Profile = if this == Rules then Measured else Rules

  /** As one would say it. */
  def said: String = if this == Rules then "the rules" else "the measured set"

  /** As it is kept between runs. */
  def written: String = if this == Rules then "rules" else "measured"

private object Profile:
  def read(written: String): Option[Profile] = values.find(_.written == written)

/** Compares the two sets on the engine's own passes and records what was decided. This is a
  * state machine of values, driven by `Adaptive` with every pass of the scheduler and the
  * state of the card (`CardState`).
  *
  * The card and its state do not say which set is faster for a few requests. On three RTX A4000
  * with two requests the rules were 9 to 18% faster. With three requests the measured set was
  * 19 to 23% faster on two of them and 7% slower on the third. With four and eight requests
  * the two sets were level. On an RTX 3060, throttled by its power limit as those are, the
  * rules were a fifth slower with three. Pass times at a steady load are even: the medians of
  * blocks of two seconds differ by 0.3 to 0.6%. Blocks of two seconds in the order current set,
  * other set, other set, current set can therefore tell a one percent difference apart. That
  * order also cancels the growth of pass time with the requests' positions, which is larger
  * than the noise.
  *
  * So for every number of requests (in the entries of `RowSharing.Measured`: two, three, four,
  * and five to eight, which go as eight do) and for every state of the card, four blocks of
  * such passes are timed, two of each set, after a quarter of a second in which the set switched
  * to settles. A pass that is not a step of those requests is not counted.
  * Examples are a prompt that joins, and a step of more or fewer requests while one ends and
  * the next begins. The block waits for the next step of the same number of requests. A block
  * that has not filled within `Open` is thrown away together with its group of four. So is a
  * group of four in progress when the state changes. They are begun again with the next pass
  * that can count, up to `MostAttempts` times. The other set wins if it was faster by more
  * than the larger of `Margin` and the gap between the two blocks of the current set
  * (`Comparison.threshold`). Otherwise the current set stays. Where requests come and go, the
  * positions jump between blocks, the two blocks of the current set differ more, and the margin
  * grows with them.
  *
  * A pair is compared twice. The first look happens once its state has stood for `Early`, and
  * uses one group of four blocks. What wins it is taken at once but not kept, so a card whose
  * two sets differ clearly from the start has the faster set after a dozen seconds. Where the
  * noise fools one group of four, the two sets are within the noise of each other, and the
  * switch costs nothing. The second comparison happens once the state has stood for a while
  * (`settled`). Its winner is kept, so the pair is not compared again. Where the other set won
  * the first group of four, it uses two groups of four. The first seconds of a cool card are
  * faster, and a first look can mislead.
  *
  * For a state with nothing decided, the current set is the one the engine took before it
  * compared anything: the rules for a card that `PowerLimit` saw throttled, and the measured
  * set for any other card. For heat it is the set that was current when the heat began,
  * because the clock continues to slide for a minute after.
  */
private object Comparing:
  /** The request counts whose choice is compared, each the key number that stands for its range. */
  val Keys: Seq[Int] = RowSharing.AtWork.toSeq

  /** The key that stands for `n` requests, where their choice is compared. */
  def key(n: Int): Option[Int] = Option.when(n >= 2 && n <= Kernels.MaxRowsPerPass)(Keys.find(_ >= n)).flatten

  /** The requests that a key stands for, in words: "3", "5 to 8". */
  def label(key: Int): String =
    val first = Keys.takeWhile(_ < key).lastOption.fold(key)(_ + 1)
    if first == key then key.toString else s"$first to $key"

  /** A block lasts two seconds of passes, after a quarter of a second that is not counted when
    * the set was switched or the group of four began.
    */
  val Block  = 2_000_000_000L
  val Settle = 250_000_000L

  /** How long a block may stay open, from the pass before its first to its last: ten seconds,
    * where a steady load fills it in two and a quarter. If it stayed open longer, its halves
    * could belong to a card that warmed or cooled between them. An idle card cools by ten
    * degrees in ten seconds, and the card state is read only while it works.
    */
  val Open = 10_000_000_000L

  /** How long a state has to have stood before a pair is first looked at: three seconds of
    * work, so the state is stated with some readings behind it.
    */
  val Early = 3_000_000_000L

  /** How long a state has to have stood before the comparison that is kept: a minute of work
    * for heat, in which an RTX A4000 continued to lower its clock, and half a minute for the
    * others. Compared in the first seconds of the power limit, two requests of qwen3:14b on
    * the A4000 found the two sets level (+0.9%, at 4 to 12 s, while the card was still cool).
    * From 20 to 50 s, still held by the power limit and not yet by heat, the rules were 15%
    * faster (62.0 against 54.0 tokens a second). The first seconds of a cool card are faster.
    */
  def settled(state: CardState): Long = if state == CardState.ByHeat then 60_000_000_000L else 30_000_000_000L

  /** How often a group of four blocks is begun again for a pair in one process, before the
    * pair is left undecided. Without this limit, a load that never fills a block within `Open`
    * (a few requests now and then, with pauses between) would spend half of every attempt on
    * the other set.
    */
  val MostAttempts = 8

  /** A pass of the scheduler: its sequences and rows, whether the backend launched it as a
    * step of every sequence with the set that `profile` gives, the nanoseconds it took, and
    * when it ended (`System.nanoTime`).
    */
  final case class Pass(sequences: Int, rows: Int, stepped: Boolean, nanos: Long, at: Long):
    /** The number of requests in a step whose choice is compared, if it is such a step. */
    def step: Option[Int] = Option.when(stepped && rows == sequences && key(sequences).isDefined)(sequences)

  /** How a pair came to be decided. */
  enum How:
    case Kept
    /** Compared in this process: how much faster the other set was in each group of four, as
      * a ratio less one, and the margin each had to beat.
      */
    case Compared(gains: Seq[Double], margins: Seq[Double])

  final case class Decision(profile: Profile, how: How)

  /** Four blocks under way for a pair: `n` requests in `state`, whether they are the first
    * look, when the current block began, the blocks timed so far (the mean nanoseconds of
    * their passes), what the other set gained in a first group of four that it won and the
    * margin it beat, and the current block: what is still to settle, and the nanoseconds and
    * passes counted.
    */
  final case class Run(
      state: CardState, key: Int, n: Int, early: Boolean, began: Long, blocks: Vector[Double] = Vector.empty, won: Option[(Double, Double)] = None,
      settling: Long = Settle, sum: Long = 0, passes: Int = 0,
  ):
    /** Whether the current block is one of the other set: the second and the third. */
    def onOther: Boolean = blocks.size == 1 || blocks.size == 2

    /** Whether anything was counted yet: a run dropped before that is no attempt. */
    def counting: Boolean = blocks.nonEmpty || passes > 0

  /** What happened, to be reported and kept. */
  enum Event:
    /** A pair was looked at first, after `seconds` of passes: what won is current from now on,
      * where `before` was current, but it is not kept.
      */
    case Looked(state: CardState, key: Int, before: Profile, decision: Decision, seconds: Double)

    /** A pair was decided by comparing, after `seconds` of passes: what was decided is current
      * from now on, where `before` was current, and it is kept.
      */
    case Decided(state: CardState, key: Int, before: Profile, decision: Decision, seconds: Double)

  /** The comparison state machine.
    *
    * @param verdict    the set that is current where nothing was decided for a state
    * @param comparable the request counts whose two sets differ and whose choice no `tune` kept
    * @param decided    what was decided, kept from earlier runs or compared here
    * @param looked     what a first look found for a pair, used but not kept
    * @param state      the state of the card that `standing` is for
    * @param standing   the set that is current for each key in that state, where it is not `verdict`
    * @param attempts   how often a group of four was thrown away for a pair
    * @param spent      nanoseconds of passes while a pair was compared, since its first look ended
    * @param run        the four blocks under way
    */
  final case class Machine(
      verdict: Profile, comparable: Set[Int] = Set.empty, decided: Map[(CardState, Int), Decision] = Map.empty,
      looked: Map[(CardState, Int), Decision] = Map.empty, state: Option[CardState] = None, standing: Map[Int, Profile] = Map.empty,
      attempts: Map[(CardState, Int), Int] = Map.empty, spent: Map[(CardState, Int), Long] = Map.empty, run: Option[Run] = None, singletonDiffers: Boolean = false, interruptions: Long = 0,
  ):
    /** The set that is current for the requests of `key`. */
    def stands(key: Int): Profile = standing.getOrElse(key, verdict)

    /** The set that the requests of `key` use in the next pass. */
    def profile(key: Int): Profile = run.filter(r => r.key == key && r.onOther).fold(stands(key))(_ => stands(key).other)

    /** Whether a pair is left undecided in this process, with all its attempts spent. */
    def gaveUp(pair: (CardState, Int)): Boolean = attempts.getOrElse(pair, 0) >= MostAttempts

    /** The machine after `pass`, with the card seen as `seen`, and what was decided. */
    def after(pass: Pass, seen: Option[CardState.Seen]): (Machine, Option[Event]) =
      val entered = seen match
        case None => if run.isEmpty then this else copy(run = None)
        case Some(now) =>
          val fresh = if now.interruptions == interruptions then this else copy(run = None, interruptions = now.interruptions)
          fresh.within(now.state)
      entered.run match
        case Some(run) => entered.going(run, pass)
        case None      => pass.step.flatMap(n => entered.starting(n, pass, seen)).fold((entered, None))(run => entered.copy(run = Some(run)).going(run, pass))

    /** The machine in state `now`. A change of state throws away the four blocks under way.
      * The current set is what was decided or looked at for the new state, or what the state
      * starts from.
      */
    private def within(now: CardState): Machine =
      if state.contains(now) then this
      else
        val standing = Keys.map { k =>
          val found = decided.get((now, k)).orElse(looked.get((now, k))).map(_.profile)
          k -> found.getOrElse(if now == CardState.ByHeat then stands(k) else verdict)
        }.toMap
        dropped.copy(state = Some(now), standing = standing)

    /** Four blocks begun for `n` requests with `pass`, if their pair is to be compared now. */
    private def starting(n: Int, pass: Pass, seen: Option[CardState.Seen]): Option[Run] =
      for
        k     <- key(n)
        now   <- seen
        if comparable(k) && state.contains(now.state)
        pair   = (now.state, k)
        if !decided.contains(pair) && !gaveUp(pair)
        early <- due(pair, now.since)
      yield Run(now.state, k, n, early, pass.at - pass.nanos)

    /** Which comparison is due for an undecided pair whose state has stood for `since`: the
      * first look (true), the comparison that is kept (false), or none yet. If a state has
      * already stood long enough for the second comparison when it is first seen with these
      * requests, the first look is skipped.
      */
    private def due(pair: (CardState, Int), since: Long): Option[Boolean] =
      if since >= settled(pair(0)) then Some(false) else Option.when(since >= Early && !looked.contains(pair))(true)

    /** The machine without the blocks under way, with an attempt counted if anything in them was counted. */
    private def dropped: Machine = run.filter(_.counting).fold(copy(run = None)) { r =>
      val pair = (r.state, r.key)
      copy(run = None, attempts = attempts.updated(pair, attempts.getOrElse(pair, 0) + 1))
    }

    /** The machine with `pass` added to the blocks under way. The blocks are thrown away if the
      * current block has been open too long, and the pass is not counted if it is not a step
      * of their requests.
      */
    private def going(run: Run, pass: Pass): (Machine, Option[Event]) =
      val pair = (run.state, run.key)
      val so   = copy(spent = spent.updated(pair, spent.getOrElse(pair, 0L) + pass.nanos))
      if pass.at - run.began > Open then (so.dropped, None)
      else if !pass.step.contains(run.n) then (so, None)
      else if run.settling > 0 then (so.copy(run = Some(run.copy(settling = run.settling - pass.nanos))), None)
      else
        val counted = run.copy(sum = run.sum + pass.nanos, passes = run.passes + 1)
        if counted.sum < Block then (so.copy(run = Some(counted)), None)
        else
          val blocks = counted.blocks :+ counted.sum.toDouble / counted.passes
          // A switch of the set comes before the second block and the fourth.
          if blocks.sizeIs < 4 then (so.copy(run = Some(counted.copy(began = pass.at, blocks = blocks, settling = if blocks.size == 2 then 0 else Settle, sum = 0, passes = 0))), None)
          else so.concluded(counted, blocks, pass.at)

    /** After four blocks: another four if the other set won the first group of the comparison
      * that is kept, otherwise what was decided or looked at.
      */
    private def concluded(run: Run, blocks: Vector[Double], at: Long): (Machine, Option[Event]) =
      val pair   = (run.state, run.key)
      val stand  = (blocks(0) + blocks(3)) / 2
      val other  = (blocks(1) + blocks(2)) / 2
      val gain   = stand / other - 1
      val margin = Comparison.threshold(Seq(Seq(blocks(0), blocks(3))))
      val before = stands(run.key)
      run.won match
        case None if gain > margin && !run.early =>
          // The current set continues into the first block of the next four, so nothing settles.
          (copy(run = Some(Run(run.state, run.key, run.n, run.early, at, won = Some((gain, margin)), settling = 0))), None)
        case first =>
          val winner   = if gain > margin then before.other else before
          val decision = Decision(winner, How.Compared(first.map(_(0)).toSeq :+ gain, first.map(_(1)).toSeq :+ margin))
          val seconds  = spent.getOrElse(pair, 0L) / 1e9
          val next     = copy(standing = standing.updated(run.key, winner), run = None)
          if run.early then (next.copy(looked = looked.updated(pair, decision), spent = spent - pair), Some(Event.Looked(run.state, run.key, before, decision, seconds)))
          else (next.copy(decided = decided.updated(pair, decision)), Some(Event.Decided(run.state, run.key, before, decision, seconds)))

  /** Bumped when the comparison protocol, or the Scala launch and rules logic, changes in a
    * way that the saved choices do not show.
    */
  val BasisVersion = "row comparison v1"

  /** The identity of one comparison: the kernels, compiler and target that run it, and both
    * installed sets with their calibration thresholds. The order of the choices does not
    * matter, and neither timings nor addresses are part of it.
    */
  def basis(build: String, choices: Seq[String]): String =
    val parts = Seq(BasisVersion, build) ++ choices.sorted
    Kept.key(parts*)

  /** The key under which the set that won for a pair is kept between runs, in the store of a
    * card with a model (`PowerLimit.store`).
    */
  def kept(state: CardState, key: Int): String = s"set for ${label(key)} requests, ${state.written}"

  /** The stored form of a pair's winner under `basis`. */
  def write(profile: Profile, basis: String): String = s"${profile.written}@$basis"

  /** What was kept of the pairs under `basis`. A line without this basis is no decision. */
  def read(lookup: String => Option[String], basis: String): Map[(CardState, Int), Decision] =
    def winner(written: String): Option[Profile] = written.split('@') match
      case Array(profile, under) if under == basis => Profile.read(profile)
      case _                                       => None
    (for s <- CardState.values.toSeq; k <- Keys; p <- lookup(kept(s, k)).flatMap(winner) yield (s, k) -> Decision(p, How.Kept)).toMap
