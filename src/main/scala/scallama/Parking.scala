package scallama

import scallama.backend.{KvParking, StateParking}
import scallama.model.{Fork, Input, ParkedRows, ParkedStates, Transformer}
import scala.util.Try
import scala.util.control.NonFatal

/** Parks what the slots of a scheduler lose and brings it back (docs/design.md, "Parked
  * conversations"): before a slot's history is written over or given up, it goes
  * to a store in host memory where that pays, and a prompt that begins with what the store has gets that copied into
  * its slot instead of reading it again. All of it happens on the scheduler's thread,
  * between passes.
  *
  * @param identity what the keys and values are of, beside the layout and format of the
  *                 cache that are added here: the weights. Pages are only ever found under
  *                 the identity they were parked with.
  * @param times    what a page takes here, which the backend's steps keep (`Parking.Timed`)
  *                 where the cost of parking is weighed
  */
private abstract class Parking[M <: Transformer & Singleton](identity: String, val times: Parking.Times):
  import ParkedStore.Rows
  val model: M

  protected def store: ParkedStore[?]
  protected def pageBytes: Long
  protected lazy val of = s"$identity|${model.backend.kvFormat}|${model.config.kvWidths.mkString(",")}|$pageBytes"

  def budget: Long   = store.budget
  def use: ParkedUse = store.use

  /** Gives the host back what it is short of; asked every `Parking.RelievedSeconds` at most. */
  def relieve(): Unit = if relieved.due() then store.relieve(): Unit
  private val relieved = Parking.Every(Parking.RelievedSeconds)

  /** The next command of an idle scheduler: it waits for one, but where the store holds
    * memory only `RelievedSeconds`, so that it looks at what the host has left; None then.
    */
  def next(inbox: java.util.concurrent.BlockingQueue[Command]): Option[Command] =
    if store.use.bytes > 0 then Option(inbox.poll(Parking.RelievedSeconds, java.util.concurrent.TimeUnit.SECONDS)) else Some(inbox.take())

  /** The tuning changed: what is parked was not written under the schedule that holds now. */
  def unfix(): Unit = store.unfix()

  def close(): Unit = store.close()

  /** A prompt of `salt` arrives: the store learns where it ends, and whether it goes on from
    * an earlier prompt (`ParkedStore.arrived`).
    */
  def arrives(salt: String, prompt: Array[Input]): Unit =
    store.arrived(ParkedStore.chain(ParkedStore.seed(of, salt), prompt.length)(prompt(_)).toIndexedSeq)

  /** A pass took `nanos` for its sequences' `rows`, so many of each: what reading a page
    * takes, where one of them read a page of its prompt or more. A pass of single rows is
    * decoding, and one of few rows is mostly what every pass costs, whatever it reads.
    */
  def read(rows: Iterable[Int], nanos: Long): Unit = if rows.exists(_ >= Rows) then times.read.took(rows.sum.toDouble / Rows, nanos / 1e6)

  /** `session` begins another prompt. `goesOn` says whether that is the next turn of the conversation it holds or got back. */
  def begins(session: model.Session, goesOn: Boolean): Unit = ()

  /** The next conversation that begins takes the slot of one of `sessions`: the memory they will need in the store can be taken before that,
    * for `share` of the time of the passes.
    */
  def expects(sessions: Iterable[model.Session], share: Double): Unit = ()

  /** Whether the next page parked takes its memory from the host. */
  protected def memory: Option[Double] = times.memory.ms.filter(_ => store.fresh)

  /** Parks what `session` holds, a conversation of `salt`, as far as that pays. A failure to copy leaves the
    * conversation unparked and is said, not thrown: the request that takes the slot is not
    * the one it concerns.
    */
  def park(session: model.Session, salt: String): Unit

  /** Parks what `session` holds, a conversation of the salt its history has. */
  def park(session: model.Session): Unit = park(session, session.history.cacheSalt)

  /** The store for idle sequences whose memory is wanted (`IdleMemory`), whether they came back before or not:
    * who gives their memory up has weighed that. The price is the store's (`Parking.pays`).
    */
  val idle: IdleMemory.Host[model.Session] = new IdleMemory.Host[model.Session]:
    private def nanos(step: Parking.PageTime, copying: Double): Double = step.ms.fold(copying)(_ * 1e6)
    def out(copying: Double): Double = nanos(times.out, copying) + (if store.fresh then nanos(times.memory, 0.0) else 0.0)
    def wayBack(session: model.Session, copying: Double): Option[Double] = leaves(session).map(_ * (out(copying) + nanos(times.back, copying)))
    def parkMore(session: model.Session, most: Int): Option[Int] = Parking.this.parkMore(session, most)

  /** How many pages an idle sequence is that goes to the store; None where it does not go there, or where that does not pay. */
  protected def leaves(session: model.Session): Option[Int]
  /** As `IdleMemory.Host.parkMore`. */
  protected def parkMore(session: model.Session, most: Int): Option[Int]

  /** Brings back more of the prompt of `command` than the slot has, of which it keeps `kept`, and more than
    * `elsewhere`, what another slot can give of it. Where there is more, the slot's own conversation, of the salt
    * `held`, is parked first. How much the slot holds then; none where nothing came back.
    */
  def bringBack(session: model.Session, command: Command, held: String, kept: Int, take: Parking.Take, elsewhere: Int = 0): Option[Int]

  /** Brings back the whole pages the store has of `text` behind those `session` holds of it, where its pages can be parked: of a
    * request that was put aside (`SchedulerPool`), whose pages went to the store whether its conversation had come back before
    * or not. What does not come back is read again.
    */
  def returns(session: model.Session, text: Array[Input]): Unit = ()

  protected def said(what: String)(error: Throwable): Unit = Console.err.println(s"$what: ${error.getMessage}")
  protected def unparked(error: Throwable): Unit = Console.err.println(Parking.unparked(error))

/** The parking of whole pages, for models whose sequences go on from any of them. The pages of a conversation are parked
  * where it has come back before (`arrives`) and a copy pays (`Parking.pays`).
  *
  * @param rows    the model's sequences as they park pages
  * @param returns how often a parked page is taken to come back where the cost is weighed;
  *                None parks whatever came back
  */
private final class PageParking[M <: Transformer & Singleton](val rows: ParkedRows[M], identity: String, times: Parking.Times = Parking.Times(), returns: Option[Int] = None,
    beginsAnew: Transformer#Session => Unit = _ => ())
    extends Parking[M](identity, times):
  import ParkedStore.Rows
  val model: rows.model.type = rows.model
  protected val store: ParkedStore[rows.via.Page] = Parking.store(rows.via)
  protected def pageBytes: Long = rows.via.pageBytes

  /** Whether a copy to the host pays now, by the engine's own times (`Parking.pays`): the
    * memory counts where the next page takes it from the host.
    */
  private def pays: Boolean = returns.forall { often =>
    Parking.pays(read = times.read.ms, memory = memory, out = times.out.ms, back = times.back.ms, often)
  }
  private val measured = Parking.Every(Parking.MeasuredSeconds)

  /** Parks the whole pages of what `session` holds, a conversation of `salt` that has come
    * back before (`ParkedStore.cameBack`), as far as they are not parked yet and a copy pays.
    * Where it does not pay, one page more is parked every `Parking.MeasuredSeconds` all the
    * same, which measures its memory and its copy again: a slow copy that was no rule, or a
    * host that got faster, does not end parking for good. A failure to copy leaves the
    * conversation unparked and is said, not thrown: the request that takes the slot is not
    * the one it concerns.
    */
  def park(session: model.Session, salt: String): Unit = park(session, salt, besides = IndexedSeq.empty)

  private def park(session: model.Session, salt: String, besides: IndexedSeq[ParkedStore.Key]): Unit =
    if rows.parks(session) && session.position >= Rows then
      val keys = pagesOf(session, salt)
      if store.cameBack(keys) then
        // (The page to measure is asked for only where the conversation has one that is not parked.)
        def one = Some(store.leading(keys.iterator).length + 1).filter(_ <= keys.length && measured.due())
        val most = if pays then keys.length else one.getOrElse(0)
        if most > 0 then copied(session, keys.take(most), besides): Unit

  private def pagesOf(session: model.Session, salt: String): IndexedSeq[ParkedStore.Key] =
    ParkedStore.chain(ParkedStore.seed(of, salt), session.position)(session.history(_)).toIndexedSeq

  /** Copies the pages `keys` of `session` that are not parked yet, and says how many of them are now. */
  private def copied(session: model.Session, keys: IndexedSeq[ParkedStore.Key], besides: IndexedSeq[ParkedStore.Key]): Int =
    Try {
      // Bringing the cache back can park another slot with the same pages. Do that before the store takes memory for any of them.
      if session.reservedPositions == 0 then
        val shared = keys.iterator.zip(besides.iterator).takeWhile(_ == _).length
        val room = budget / pageBytes - (besides.length - shared)
        if !store.holds(keys.take(room.min(keys.length).toInt)) then rows.bringCache(session)
      store.park(keys, session.fixedPrefix / Rows, besides)(rows.out(session, _, _))
    }.recover { case NonFatal(error) =>
      unparked(error)
      0
    }.get

  protected def leaves(session: model.Session): Option[Int] = Option.when(rows.parks(session) && session.position >= Rows && pays)(session.position / Rows)
  protected def parkMore(session: model.Session, most: Int): Option[Int] =
    val keys = pagesOf(session, session.history.cacheSalt)
    val there = store.leading(keys.iterator).length
    if there == keys.length then Some(0)
    else Some(copied(session, keys.take(there + most), IndexedSeq.empty)).filter(_ > there).map(keys.length - _)

  override def returns(session: model.Session, text: Array[Input]): Unit =
    if rows.parks(session) && session.position % Rows == 0 then
      // The last input is read in the slot itself, as that of a prompt is.
      val keys  = ParkedStore.chain(ParkedStore.seed(of, session.history.cacheSalt), text.length - 1)(text(_)).toIndexedSeq
      val start = session.position
      Try(rows.back(session, text, store.fixedLeading(keys.iterator) * Rows)(() => store.leading(keys.iterator))).recover { case NonFatal(error) =>
        said("the pages of a request that was put aside were not brought back")(error)
        session.truncate(start)
      }.get: Unit

  /** Bring back a longer prefix than the slot can keep under this request's schedule.
    * A parked match can be a sibling, even if the slot holds no evidence of its old tail.
    * Recheck the pages and their certification after making room on the device.
    */
  def bringBack(session: model.Session, command: Command, held: String, kept: Int, take: Parking.Take, elsewhere: Int): Option[Int] =
    val prompt = command.inputs
    val limit = prompt.length - 1
    if !command.continues || command.aloud || !rows.parks(session) || prompt.length > session.contextSize || limit / Rows * Rows <= kept then None
    else
      val seed = ParkedStore.seed(of, CacheSalt.saltOf(command))
      def chain = ParkedStore.chain(seed, limit)(prompt(_))
      val boundary = take.boundary(store.fixedLeading(chain) * Rows, sibling = true)
      val matching = store.leading(chain, fixedOnly = boundary.isDefined).length
      val count = Parking.wholePages(matching, boundary)
      val back = Option.when(count * Rows > kept) {
        beginsAnew(session)
        val keys = chain.take(count).toIndexedSeq
        park(session, held, besides = keys)
        val own = boundary.fold(kept)(_ => kept.min(session.fixedPrefix))
        val from = Parking.wholePages(own / Rows, boundary) * Rows
        if session.truncate(from) != from then session.truncate(0): Unit
        val start = session.position
        def pages() =
          val found = store.leading(keys.iterator, fixedOnly = boundary.isDefined)
          found.take(Parking.wholePages(found.length, boundary))
        Try(rows.back(session, prompt, store.fixedLeading(keys.iterator) * Rows)(pages)).recover { case NonFatal(error) =>
          said("a parked conversation was not brought back")(error)
          session.truncate(start)
        }.get
      }
      store.asked(back.fold(0)(end => (end - kept).max(0)))
      back

private object Parking:
  /** What is said of a conversation that was not parked for `error`. Rows that wait in host memory beside their slot
    * have to come back to the card to be read, and a card that has no memory for their cache then (which the cache
    * says as a context that holds nothing) loses them: said as that, since nothing is wrong with a prompt.
    */
  def unparked(error: Throwable): String = error match
    case scallama.model.ContextOverflow(_, 0) => "a conversation that waited in host memory is given up: the card has no memory to bring it back, as parking it needs"
    case _ => s"a conversation was not parked: ${error.getMessage}"

  /** A store of pages that `via` gets from the host. */
  def store(via: KvParking[?]): ParkedStore[via.Page] = ParkedStore[via.Page](via.pageBytes, via.budget, new ParkedStore.Host[via.Page]:
    def allocate(bytes: Long): Option[via.Page] = via.allocate()
    def free(page: via.Page): Unit              = via.free(page)
    def short: Long                             = via.short
  )

  enum Take:
    case All
    case Fixed(round: Int => Int)
    case FixedFrom(minimum: Int, round: Int => Int)

    def boundary(certified: => Int, sibling: Boolean): Option[Int => Int] = this match
      case Fixed(round) => Some(round)
      case FixedFrom(minimum, round) if sibling && certified >= minimum => Some(round)
      case _ => None

  /** A restore ends on both a page and a pass boundary, even when neither divides the other. */
  def wholePages(pages: Int, boundary: Option[Int => Int]): Int = boundary.fold(pages) { round =>
    @scala.annotation.tailrec def aligned(n: Int): Int =
      val next = round(n * ParkedStore.Rows) / ParkedStore.Rows
      if next == n then n else aligned(next)
    aligned(pages)
  }

  /** How often a parked page is taken to come back: three times, a stated default. A
    * conversation is parked once it came back, and how often it returns after that nobody
    * knows. Where every turn loses its slot, the pages of conversations of six turns came
    * back 2.4 times each and those of twelve turns 5.4 times (tokens restored by tokens
    * parked). With two returns, a card and host on which a page pays from the third return
    * parks nothing, where parking brings the first token of conversations of twelve turns a
    * quarter sooner (109 ms against 149); with three it parks, and over six turns the first
    * token comes 7% later there (85.5 ms against 80).
    */
  val Returns = 3

  /** Whether parking a page pays, in milliseconds a page: `memory` to take it from the host
    * where the store has none to use again, `out` to copy it out of a cache, and `back` each
    * of the `returns` times it comes back, against `read` to read its positions again as
    * often. It does until a prompt was read and a page copied out, so the first conversation
    * parked says what a page costs here; and coming back counts for nothing until a page did.
    * The copy out does not say what the copy back takes: on one host a page goes out in
    * 3.6 ms and comes back in 0.5, and taken for the same it would end parking that gains.
    */
  def pays(read: Option[Double], memory: Option[Double], out: Option[Double], back: Option[Double], returns: Double = Returns): Boolean =
    (for reading <- read; copy <- out yield memory.getOrElse(0.0) + copy + returns * back.getOrElse(0.0) <= returns * reading).getOrElse(true)

  /** How often a parked page is taken to come back by an engine of `options` that weighs
    * what parking costs, which is its own choice: `Returns`, or for a comparison what
    * `Messages.ParkedReturnsVariable` says, a whole number from 1. None where the engine is
    * told not to adapt to its times: whatever came back is parked then. A value that is no
    * such number is refused when a model is loaded, whatever the engine parks: a comparison
    * that ran with a word the engine ignored would compare nothing and say otherwise.
    */
  def returns(options: EngineOptions, setting: Option[String] = sys.env.get(Messages.ParkedReturnsVariable)): Option[Int] =
    val often = setting.filter(_.nonEmpty).fold(Returns) { said =>
      said.toIntOption.filter(_ >= 1).getOrElse(throw IllegalArgumentException(s"${Messages.ParkedReturnsVariable} is a whole number from 1, not '$said'"))
    }
    Option.when(options.adapting)(often)

  /** The part of the time of passes that taking host memory ahead may hold them up while they only read prompts. Beside
    * answers it is that of the other copies nobody asked for (`IdleMemory.Share`).
    */
  val AheadShare = 0.2

  /** How many runs of a step its time for a page is taken from: the last four. */
  val Runs = 4

  /** How often at most a page is parked where a copy does not pay, for its times to be
    * measured again: every ten seconds, a stated default. Where copies were slowest a page
    * took about 30 ms (docs/design.md), so this costs three thousandths of the time and holds the
    * streams up that long; and parking that was given up for a slow copy that was no rule is
    * back as soon.
    */
  val MeasuredSeconds = 10

  /** What a step takes for one page, in milliseconds: the least of its last `Runs` runs. A
    * run that something else held up, the first one above all, says nothing about the step,
    * and none runs faster than the step is. It changes with every run, on the scheduler's
    * thread, which is the only one to ask.
    */
  final class PageTime:
    private var last = Vector.empty[Double]
    def ms: Option[Double] = last.minOption

    /** A run took `ms` for `pages` pages, where it did any. */
    def took(pages: Double, ms: Double): Unit = if pages > 0 then last = (last :+ ms / pages).takeRight(Runs)

    /** Runs `step` and takes its time as that of the `pages` it says it did. */
    def timed[A](pages: A => Int)(step: => A): A =
      val began  = System.nanoTime()
      val result = step
      took(pages(result), (System.nanoTime() - began) / 1e6)
      result

  /** What a page takes on this host and card, from the engine's own work: its memory from
    * the host, the copy out of a cache, the copy back, and reading its positions in a prompt.
    */
  final class Times:
    val (memory, out, back, read) = (PageTime(), PageTime(), PageTime(), PageTime())

  /** The pages of `inner`, with what its steps take for a page kept in `times`: only the
    * steps themselves, not what is done around them to make room.
    */
  final class Timed[C](val inner: KvParking[C], times: Times) extends KvParking[C]:
    type Page = inner.Page
    def pageBytes: Long                          = inner.pageBytes
    def budget: Long                             = inner.budget
    def allocate(): Option[Page]                 = times.memory.timed[Option[Page]](_.size)(inner.allocate())
    def free(page: Page): Unit                   = inner.free(page)
    def short: Long                              = inner.short
    def out(cache: C, page: Int, to: Page): Unit = times.out.timed[Unit](_ => 1)(inner.out(cache, page, to))
    def in(cache: C, page: Int, from: Page): Unit = times.back.timed[Unit](_ => 1)(inner.in(cache, page, from))

  /** How often at most the host is asked what memory it has, for the store to give back
    * what it is short of: reading it costs some ten microseconds, a second is soon enough
    * for memory that fills over seconds, and an idle engine wakes for it as often.
    */
  val RelievedSeconds = 1

  /** True once every `seconds`, and the first time. */
  final class Every(seconds: Int):
    private val next = new java.util.concurrent.atomic.AtomicLong(System.nanoTime())
    def due(): Boolean =
      val now = System.nanoTime()
      val is = now >= next.get()
      if is then next.set(now + seconds * 1_000_000_000L)
      is

  /** Why the conversations of a looped model are not parked whose context is longer than what most of its layers keep. */
  val Ringed = "a model most layers of which keep only a window of a long text"

  /** The parking of `model`'s slots under `options`: None where it is switched off, else the
    * parking or why there is none. `drafting` says whether a small model drafts ahead.
    */
  def of[M <: Transformer & Singleton](model: M, options: EngineOptions, identity: String, drafting: Boolean, sharing: Boolean,
      beginsAnew: Transformer#Session => Unit = _ => ()): Option[Either[String, Parking[M]]] =
    val often = returns(options)
    Option.when(!options.parkedBytes.contains(0L)) {
      // A parked page is the rows of every layer at its positions, and a ring holds only the last of them.
      val ringed = Option.when(ParkedStates.ringed(model, options.contextSize))(Parking.Ringed)
      (options.parkingUnmet(model.config, drafting, sharing).headOption.orElse(model.placement.map(_ => "KV split between processor and card")).orElse(ringed)).toLeft(()).flatMap { _ =>
        if Fork.possible(model) then
          model.backend.stateParking(ParkedStates.shape(model, options.contextSize), ParkedStates.reading(model), options.parkedBytes).map(stateful[M](model, identity, often, beginsAnew))
        else model.backend.kvParking(model.config.kvWidths.toIndexedSeq, options.parkedBytes).map(weighing[M](model, identity, often, beginsAnew))
      }
    }

  /** The parking of `model`'s slots by `via` that weighs what a page costs for `returns`
    * returns, by the times it takes of `via`'s steps; None parks whatever came back.
    */
  def weighing[M <: Transformer & Singleton](model: M, identity: String, returns: Option[Int], beginsAnew: Transformer#Session => Unit = _ => ())(via: KvParking[model.backend.KvCache]): Parking[M] =
    val times = Times()
    PageParking[M](ParkedRows[M](model)(Timed(via, times)), identity, times, returns, beginsAnew)

  /** The same for a model with recurrent state. */
  def stateful[M <: Transformer & Singleton](model: M, identity: String, returns: Option[Int], beginsAnew: Transformer#Session => Unit = _ => ())(via: StateParking[model.backend.KvCache, model.backend.Memory]): Parking[M] =
    val times = Times()
    StatefulParking[M](ParkedStates[M](model)(StatefulParking.Timed(via, times)), identity, times, returns, beginsAnew)
