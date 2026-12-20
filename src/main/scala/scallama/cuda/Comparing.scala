package scallama.cuda

import scallama.Comparison

/** The two sets of choices for the products of a few rows between which the engine chooses
  * at work (`Adaptive`).
  */
private enum Profile:
  /** The rules for a card that its power limit throttles: for one to three input rows at
    * most two warps on a weight row, from four on tiles where there are tiles
    * (`RowSharing.MostWhenThrottled`, `RowSharing.TilesFrom`). Heat also caps one unseeded
    * row. Stable singleton arithmetic keeps its unrestricted field.
    */
  case Rules

  /** What the measurement at load found with every way tried. */
  case Measured

  def other: Profile = if this == Rules then Measured else Rules

  /** As one would say it. */
  def said: String = if this == Rules then "the rules" else "the measured set"

  /** As it is kept between runs. */
  def written: String = if this == Rules then "rules" else "measured"

private object Profile:
  def read(written: String): Option[Profile] = values.find(_.written == written)

/** How the engine compares the two sets on its own passes, and what it decided: a state
  * machine of values, which `Adaptive` drives with every pass of the scheduler and the
  * state of the card (`CardState`).
  *
  * Which set is faster for a few requests cannot be told from the card or its state: on
  * three RTX A4000 with two requests the rules were 9 to 18% ahead, with three the measured
  * set was 19 to 23% ahead on two of them and 7% behind on the third, with four and eight
  * they were level; on an RTX 3060, throttled by its power limit as those are, the rules
  * were a fifth behind with three. Pass times at a steady load are even: the medians of
  * blocks of two seconds differ by 0.3 to 0.6%, so that blocks of two seconds in the order
  * what stands, the other, the other, what stands tell a percent apart, and that order
  * cancels the growth of the pass time with the requests' positions, which is larger than
  * the noise.
  *
  * So for every number of requests (in the places of `RowSharing.Measured`: two, three, four,
  * and five to eight, which go as eight do) and every state of the card, four blocks of
  * such passes are timed, two of each set, after a quarter of a second in which what was
  * switched to settles. A pass that is not a step of those requests (a prompt that joins,
  * a step of more or fewer requests while one ends and the next begins) is not counted:
  * the block waits for the next step of as many requests. A block that has not filled
  * within `Open` is thrown away with its four, and so is a four under way when the state
  * changes; they are begun again with the next pass that can count, up to `MostAttempts`
  * times. The other set wins if it was faster by more than the larger of `Margin` and
  * the gap between the two blocks of what stands (`Comparison.threshold`); otherwise what
  * stands stays. Where requests come and go, the positions
  * jump between blocks, the two blocks of what stands differ more and the margin grows
  * with them.
  *
  * A pair is compared twice. A first look once its state has stood for `Early`, of one
  * four: what wins it is taken at once but not kept, so that a card whose two sets differ
  * clearly from the start has the faster after a dozen seconds. (Where one four is fooled
  * by the noise, the two sets are within the noise of each other, and the switch costs
  * nothing.) And once the state has stood for a while (`settled`), the comparison whose
  * winner is kept, so that it is not compared again, of two fours where the other set
  * won the first: the first seconds of a cool card are a burst, and a first look can
  * mislead.
  *
  * What stands for a state with nothing decided is the set the engine took before it
  * compared anything: the rules for a card that `PowerLimit` saw throttled, the measured set
  * for any other. For heat it is what stood when the heat began: the clock goes on sliding
  * for a minute after.
  */
private object Comparing:
  /** The numbers of requests whose choice is compared, by the number that stands for them. */
  val Keys: Seq[Int] = RowSharing.AtWork.toSeq

  /** The number that stands for `n` requests, where their choice is compared. */
  def key(n: Int): Option[Int] = Option.when(n >= 2 && n <= Kernels.MaxRowsPerPass)(Keys.find(_ >= n)).flatten

  /** As one would say the requests that a number stands for: "3", "5 to 8". */
  def label(key: Int): String =
    val first = Keys.takeWhile(_ < key).lastOption.fold(key)(_ + 1)
    if first == key then key.toString else s"$first to $key"

  /** A block's passes: two seconds, after a quarter of a second not counted where the set
    * was switched or the four were begun.
    */
  val Block  = 2_000_000_000L
  val Settle = 250_000_000L

  /** How long a block may stay open, from the pass before its first to its last: ten
    * seconds, where a steady load fills it in two and a quarter. Longer, and its halves
    * would be of a card that has warmed or cooled between them (an idle card cools by ten
    * degrees in ten seconds, and the state is read only at work).
    */
  val Open = 10_000_000_000L

  /** How long a state has to have stood before a pair is first looked at: three seconds of
    * work, for the state to be said with some readings behind it.
    */
  val Early = 3_000_000_000L

  /** How long a state has to have stood before the comparison that is kept: a minute of
    * work for heat, in which an RTX A4000 went on lowering its clock, half a minute for the
    * others. Compared in the first seconds of the power limit, two requests of qwen3:14b on
    * the A4000 found the two sets level (+0.9%, at 4 to 12 s, the card still cool); from 20
    * to 50 s, still held by the power limit and not yet by heat, the rules were 15% ahead
    * (62.0 against 54.0 tokens a second). A cool card's first seconds are a burst.
    */
  def settled(state: CardState): Long = if state == CardState.ByHeat then 60_000_000_000L else 30_000_000_000L

  /** How often four blocks are begun again for a pair, in a process, before it is left
    * undecided: a load that never fills a block within `Open` (a few requests now and then,
    * with pauses between) would otherwise spend half of every attempt on the other set.
    */
  val MostAttempts = 8

  /** A pass of the scheduler: its sequences and rows, whether the backend walked it as a
    * step of every sequence, by the set that `profile` names, the nanoseconds it took, and
    * when it ended (`System.nanoTime`).
    */
  final case class Pass(sequences: Int, rows: Int, stepped: Boolean, nanos: Long, at: Long):
    /** The requests of a step whose choice is compared, if it is one. */
    def step: Option[Int] = Option.when(stepped && rows == sequences && key(sequences).isDefined)(sequences)

  /** How a pair came to be decided. */
  enum How:
    case Kept
    /** Compared in this process: how much faster the other set was in each four, as a
      * ratio less one, and the margin each had to beat.
      */
    case Compared(gains: Seq[Double], margins: Seq[Double])

  final case class Decision(profile: Profile, how: How)

  /** Four blocks under way for a pair: `n` requests in `state`, whether they are the first
    * look, when the block at hand began, the blocks timed so far (the mean nanoseconds of
    * their passes), what the other set gained in a first four that it won and the margin it
    * beat, and the block at hand: what is still to settle, and the nanoseconds and passes
    * counted.
    */
  final case class Run(
      state: CardState, key: Int, n: Int, early: Boolean, began: Long, blocks: Vector[Double] = Vector.empty, won: Option[(Double, Double)] = None,
      settling: Long = Settle, sum: Long = 0, passes: Int = 0,
  ):
    /** Whether the block at hand is one of the other set: the second and the third. */
    def onOther: Boolean = blocks.size == 1 || blocks.size == 2

    /** Whether anything was counted yet: a run dropped before is no attempt. */
    def counting: Boolean = blocks.nonEmpty || passes > 0

  /** What happened that is to be said and kept. */
  enum Event:
    /** A pair was looked at first, after `seconds` of passes: what won stands from now on,
      * where `before` stood, but is not kept.
      */
    case Looked(state: CardState, key: Int, before: Profile, decision: Decision, seconds: Double)

    /** A pair was decided by comparing, after `seconds` of passes: what was decided stands
      * from now on, where `before` stood, and is kept.
      */
    case Decided(state: CardState, key: Int, before: Profile, decision: Decision, seconds: Double)

  /** The machine.
    *
    * @param verdict    the set that stands where nothing was decided for a state
    * @param comparable the numbers whose two sets differ and whose choice no `tune` kept
    * @param decided    what was decided, kept from earlier runs or compared here
    * @param looked     what a first look found for a pair, taken but not kept
    * @param state      the state of the card that `standing` is for
    * @param standing   the set that stands for each number in that state, where it is not `verdict`
    * @param attempts   how often four blocks were thrown away for a pair
    * @param spent      the nanoseconds of passes while a pair was compared, since its first look ended
    * @param run        the four blocks under way
    */
  final case class Machine(
      verdict: Profile, comparable: Set[Int] = Set.empty, decided: Map[(CardState, Int), Decision] = Map.empty,
      looked: Map[(CardState, Int), Decision] = Map.empty, state: Option[CardState] = None, standing: Map[Int, Profile] = Map.empty,
      attempts: Map[(CardState, Int), Int] = Map.empty, spent: Map[(CardState, Int), Long] = Map.empty, run: Option[Run] = None, singletonDiffers: Boolean = false, interruptions: Long = 0,
  ):
    /** The set that stands for the requests of `key`. */
    def stands(key: Int): Profile = standing.getOrElse(key, verdict)

    /** The set that the requests of `key` take in the next pass. */
    def profile(key: Int): Profile = run.filter(r => r.key == key && r.onOther).fold(stands(key))(_ => stands(key).other)

    /** Whether a pair is left undecided in this process, its attempts spent. */
    def gaveUp(pair: (CardState, Int)): Boolean = attempts.getOrElse(pair, 0) >= MostAttempts

    /** After `pass`, with the card seen as `seen`: the machine, and what was decided. */
    def after(pass: Pass, seen: Option[CardState.Seen]): (Machine, Option[Event]) =
      val entered = seen match
        case None => if run.isEmpty then this else copy(run = None)
        case Some(now) =>
          val fresh = if now.interruptions == interruptions then this else copy(run = None, interruptions = now.interruptions)
          fresh.within(now.state)
      entered.run match
        case Some(run) => entered.going(run, pass)
        case None      => pass.step.flatMap(n => entered.starting(n, pass, seen)).fold((entered, None))(run => entered.copy(run = Some(run)).going(run, pass))

    /** In `now`, where that is a state: a change of state throws away four blocks under way,
      * and what stands is what was decided or looked at for the new state, or what the state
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
      * first look (true), the one that is kept (false), or none yet. A state that has stood
      * long enough for the second when it is first seen with these requests skips the first.
      */
    private def due(pair: (CardState, Int), since: Long): Option[Boolean] =
      if since >= settled(pair(0)) then Some(false) else Option.when(since >= Early && !looked.contains(pair))(true)

    /** Without the blocks under way; an attempt, if anything of them was counted. */
    private def dropped: Machine = run.filter(_.counting).fold(copy(run = None)) { r =>
      val pair = (r.state, r.key)
      copy(run = None, attempts = attempts.updated(pair, attempts.getOrElse(pair, 0) + 1))
    }

    /** With `pass` in the blocks under way: thrown away if the block at hand has been open too
      * long, not counted if it is not a step of their requests.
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

    /** After four blocks: another four if the other set won the first of the comparison that
      * is kept, else what was decided or looked at.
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
          // What stands goes on into the first block of the next four, so nothing settles.
          (copy(run = Some(Run(run.state, run.key, run.n, run.early, at, won = Some((gain, margin)), settling = 0))), None)
        case first =>
          val winner   = if gain > margin then before.other else before
          val decision = Decision(winner, How.Compared(first.map(_(0)).toSeq :+ gain, first.map(_(1)).toSeq :+ margin))
          val seconds  = spent.getOrElse(pair, 0L) / 1e9
          val next     = copy(standing = standing.updated(run.key, winner), run = None)
          if run.early then (next.copy(looked = looked.updated(pair, decision), spent = spent - pair), Some(Event.Looked(run.state, run.key, before, decision, seconds)))
          else (next.copy(decided = decided.updated(pair, decision)), Some(Event.Decided(run.state, run.key, before, decision, seconds)))

  /** Bumped when the comparison protocol or the Scala launch and rules logic changes in a
    * way that the serialised choices do not show.
    */
  val BasisVersion = "row comparison v1"

  /** The identity of one comparison: the kernels, compiler and target that run it, and both
    * installed sets with their calibration thresholds. The order of the choices does not
    * matter, and neither timings nor addresses take part.
    */
  def basis(build: String, choices: Seq[String]): String =
    val parts = Seq(BasisVersion, build) ++ choices.sorted
    Kept.key(parts*)

  /** Under what the set that won for a pair is kept between runs, in the store of a card
    * with a model (`PowerLimit.store`).
    */
  def kept(state: CardState, key: Int): String = s"set for ${label(key)} requests, ${state.written}"

  /** What is kept of a pair's winner under `basis`. */
  def write(profile: Profile, basis: String): String = s"${profile.written}@$basis"

  /** What was kept of the pairs under `basis`; a line without this basis is no decision. */
  def read(lookup: String => Option[String], basis: String): Map[(CardState, Int), Decision] =
    def winner(written: String): Option[Profile] = written.split('@') match
      case Array(profile, under) if under == basis => Profile.read(profile)
      case _                                       => None
    (for s <- CardState.values.toSeq; k <- Keys; p <- lookup(kept(s, k)).flatMap(winner) yield (s, k) -> Decision(p, How.Kept)).toMap
