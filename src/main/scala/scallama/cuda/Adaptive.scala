package scallama.cuda

import scallama.withValue
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}

/** The engine's choice for a few requests, compared while serving on its own passes.
  *
  * For decode passes of two to eight requests the engine has two sets of choices: the rules
  * for a card that its power limit throttles, and what the measurement at load found with
  * every way tried (`Profile`). Neither the card nor its state says which set is faster
  * (`Comparing`). So both are measured at load, and the engine compares them on the user's
  * own passes, for each number of requests and each state of the card (`CardState`, read
  * by `CardWatch`). A first look after a few seconds takes the winner at once. A comparison
  * once the state has stood for a while keeps the winner: for the rest of the process and,
  * in the store of the card with the model, for the next start. The next start compares
  * nothing that was decided under the same comparison basis.
  *
  * A single unseeded decode step keeps the capped profile once power or heat has throttled
  * the card. Prompts and seeded requests keep the unrestricted single-row reduction. Only
  * steps of several sequences take part in a timed comparison.
  *
  * Everything here runs on the scheduler's thread, between two passes and inside them.
  * The report reads a value in an atomic reference.
  *
  * @param pciBusId where the device sits on the bus, for the management library
  * @param kept     the store of this card with this model, if anything is kept
  * @param verdict  the set that is current where nothing was decided for a state
  */
private final class Adaptive(pciBusId: String, kept: Option[Remembered], verdict: Profile) extends AutoCloseable:
  import Comparing.{Event, How}

  private val machine = AtomicReference(Comparing.Machine(verdict))
  // The comparison basis under which the kept winners were read. Calibration supplies it
  // once. A different basis clears the comparison state and reads again instead of mixing
  // decisions.
  private val currentBasis = AtomicReference(Option.empty[String])
  private val deviceThrottle = CardState.throttleOn(pciBusId)
  if verdict == Profile.Rules || PowerLimit.wasHot(kept) then deviceThrottle.set(true)
  private val cappedAtLoad = deviceThrottle.get
  // Only the scheduler knows whether this pass is an unseeded generation step.
  private val generation = ScopedValue.newInstance[Profile]()
  def unseededStep[A](pass: => A): A =
    if machine.get.singletonDiffers then generation.withValue(if deviceThrottle.get then Profile.Rules else Profile.Measured)(pass) else pass

  // The numbers of requests whose choice `tune` kept. They are never compared.
  private val tuned = AtomicReference(Set.empty[Int])
  // The watcher of the card's state, once there is something to compare.
  private val watch = AtomicReference(Option.empty[CardWatch])
  // The number of sequences in the step being run (0 between steps), and in the step run last.
  private val step   = AtomicInteger(0)
  private val walked = AtomicInteger(0)

  /** Tells which numbers of requests have two sets that differ (`comparable`), and which
    * have a choice that `tune` kept, under the comparison `basis`. It starts the watcher
    * if there is anything to compare.
    */
  def comparing(comparable: Set[Int], tunedFor: Set[Int], basis: String, singletonDiffers: Boolean = false): Unit =
    val same = currentBasis.getAndSet(Some(basis)).contains(basis)
    machine.updateAndGet { m =>
      val base =
        if same then m
        else Comparing.Machine(verdict, decided = Comparing.read(what => kept.flatMap(_(what)), basis))
      base.copy(comparable = comparable -- tunedFor, singletonDiffers = singletonDiffers)
    }: Unit
    tuned.set(tunedFor)
    if (singletonDiffers || (comparable -- tunedFor).nonEmpty) && watch.get.isEmpty then watch.set(Some(CardWatch(pciBusId)))

  /** Runs `pass`, a step of `sequences` sequences with one row each. */
  def stepping[A](sequences: Int)(pass: => A): A =
    step.set(sequences)
    try pass
    finally
      step.set(0)
      walked.set(sequences)

  /** The single-row profile for this pass, or the profile under comparison for a step
    * of several sequences. An absent profile leaves the choice made at load in place.
    */
  def profileFor(n: Int): Option[Profile] =
    val m = machine.get
    if n == 1 then Option.when(m.singletonDiffers)(generation.orElse(Profile.Measured))
    else Option.when(step.get == n)(Comparing.key(n).filter(m.comparable).map(m.profile)).flatten

  /** The sets that the numbers of requests being compared use now. A step that was
    * launched early on the device with other sets is not the same step.
    */
  def profiles: Map[Int, Profile] =
    val m = machine.get
    m.comparable.iterator.map(k => k -> m.profile(k)).toMap ++ Option.when(m.singletonDiffers)(1 -> generation.orElse(Profile.Measured))

  /** A pass of the scheduler has ended. */
  def passed(sequences: Int, rows: Int, nanos: Long): Unit =
    for w <- watch.get do
      w.pass()
      observe(Comparing.Pass(sequences, rows, walked.getAndSet(0) == sequences, nanos, System.nanoTime()), w.seen)

  def observe(pass: Comparing.Pass, seen: Option[CardState.Seen]): Unit =
    if !deviceThrottle.get && seen.exists(_.state != CardState.NotThrottled) then deviceThrottle.set(true)
    val (next, event) = machine.get.after(pass, seen)
    machine.set(next)
    event.foreach {
      case Event.Looked(state, key, before, decision, seconds) =>
        if decision.profile != before then Console.err.println(Adaptive.change(state, key, before, decision, seconds, kept = false))
      case Event.Decided(state, key, before, decision, seconds) =>
        currentBasis.get.foreach { under =>
          for store <- kept do store(Comparing.kept(state, key)) = Comparing.write(decision.profile, under)
        }
        if decision.profile != before then Console.err.println(Adaptive.change(state, key, before, decision, seconds, kept = true, persist = kept.exists(_.persist)))
    }

  def singletonReport: Option[String] =
    val m = machine.get
    Option.when(m.singletonDiffers) {
      if !deviceThrottle.get then "wide"
      else if !cappedAtLoad then "capped (changed from wide during this run)"
      else "capped"
    }

  /** What is compared, in one line, for the description of the backend. It is nothing
    * where there is nothing to compare.
    */
  def described: Option[String] =
    val m    = machine.get
    val from = m.decided.count(_(1).how == How.Kept)
    Option.when(m.comparable.nonEmpty)(
      s"several requests: for ${m.comparable.toSeq.sorted.map(Comparing.label).mkString(", ")} requests the engine compares capped and measured profiles while serving requests, " +
        "for each state of the card, and the faster is kept" + (if kept.exists(!_.persist) then " for this run only" else "") + (if from > 0 then s" ($from decided in earlier runs)" else ""))

  /** What is current for each state and number of requests, and whether it was compared. */
  def afterWork: Seq[String] =
    val m     = machine.get
    val state = watch.get match
      case None                => "nothing to compare: the two sets are the same for every number of requests, or `tune` chose"
      case Some(w) if w.mute   => "the driver does not say why the card's clock is where it is, so nothing is compared"
      case Some(w)             => w.seen.fold("no readings under load yet")(seen => f"the card is ${seen.state.said} (for ${seen.since / 1e9}%.0f s of work)")
    s"several requests, capped or measured profile: $state" +:
      CardState.values.toSeq.map { s =>
        val pairs = Comparing.Keys.map(k => s"${Comparing.label(k)} requests ${Adaptive.standing(m, tuned.get, s, k)}")
        s"  ${s.said}: ${pairs.mkString(", ")}"
      }

  def close(): Unit = watch.get.foreach(_.close())

private object Adaptive:
  /** The comparison, where it is enabled: not where the text has to repeat, not where a
    * test or a comparison said what the card is to be taken for, and not on the CPU, which
    * has no such choice.
    */
  def when(on: Boolean, pciBusId: String, kept: Option[Remembered], throttled: Boolean): Option[Adaptive] =
    Option.when(on)(Adaptive(pciBusId, kept, if throttled then Profile.Rules else Profile.Measured))

  /** What is current for a pair, and how it came to be. */
  def standing(m: Comparing.Machine, tuned: Set[Int], state: CardState, key: Int): String =
    m.decided.get((state, key)) match
      case _ if tuned(key)          => "as `tune` chose"
      case _ if !m.comparable(key)  => "the same either way"
      case Some(Comparing.Decision(p, Comparing.How.Kept)) => s"${p.said} (kept from an earlier run)"
      case Some(Comparing.Decision(p, Comparing.How.Compared(gains, _))) => s"${p.said} (compared in this run: the other set ${said(gains)})"
      case None if m.gaveUp((state, key)) => s"${m.looked.get((state, key)).fold(m.verdict)(_.profile).said} (undecided after ${Comparing.MostAttempts} attempts)"
      case None if m.run.exists(r => r.state == state && r.key == key) =>
        s"${m.stands(key).said} (being compared${if m.run.exists(_.early) then ", a first look" else ""})"
      case None if m.looked.contains((state, key)) =>
        val looked = m.looked((state, key))
        val gains = looked.how match
          case Comparing.How.Compared(gains, _) => s": the other set ${said(gains)}"
          case Comparing.How.Kept               => ""
        s"${looked.profile.said} (taken for now after a first look$gains; to be compared again)"
      case None if m.state.contains(state) => s"${m.stands(key).said} (not compared yet)"
      case None if state == CardState.ByHeat => "the current choice when thermal throttling starts (not compared yet)"
      case None => s"${m.verdict.said} (not compared yet)"

  /** How much faster the other set was in each group of four. */
  private def said(gains: Seq[Double]): String = gains.map(g => f"${g * 100}%+.1f%%").mkString(", ")

  /** The line printed when a comparison changed the set: either the first look, or the
    * comparison that is kept.
    */
  def change(state: CardState, key: Int, before: Profile, decision: Comparing.Decision, seconds: Double, kept: Boolean, persist: Boolean = true): String =
    val gains = decision.how match
      case Comparing.How.Compared(gains, _) => gains.map(g => f"${g * 100}%.1f%%").mkString(" and ")
      case Comparing.How.Kept               => ""
    val (how, next) =
      if kept && !persist then ("compared", "it is taken for this run only")
      else if kept then ("compared", "it is taken from now on and kept for this card and model")
      else ("a first look", f"it is taken for now and compared again once the card has worked ${Comparing.settled(state) / 1e9}%.0f s in this state")
    f"several requests: with ${Comparing.label(key)} requests on a card ${state.said}, the ${decision.profile.said} profile was faster than the ${before.said} profile by $gains " +
      f"($how over $seconds%.0f s of work); $next"
