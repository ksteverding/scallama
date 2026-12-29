package scallama

import scallama.backend.{KvParking, StateParking}
import scallama.model.{ContextOverflow, Fork, Input, ParkedRows, ParkedStates, Transformer}
import scala.util.control.NonFatal
import java.util.concurrent.{BlockingQueue, TimeUnit}
import java.util.concurrent.atomic.AtomicLong
import scala.annotation.tailrec

/** Parks what the slots of a scheduler lose and brings it back (docs/design.md, "Parked
  * conversations"). Before a slot's history is written over or given up, it goes to a store in
  * host memory where that pays. A prompt that begins with what the store has gets that copied
  * into its slot instead of reading it again. All of it happens on the scheduler's thread,
  * between passes.
  *
  * @param identity what the keys and values are of, in addition to the layout and format of the
  *                 cache that are added here: the weights. Pages are found only under the identity
  *                 they were parked with.
  * @param times    how long a page takes here, which the backend's steps record (`Parking.Timed`)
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

  /** Gives memory back to the host when the host is short of it; asked at most once every
    * `Parking.RelievedSeconds`.
    */
  def relieve(): Unit = if relieved.due() then store.relieve(): Unit
  private val relieved = Parking.Every(Parking.RelievedSeconds)

  /** The next command of an idle scheduler. It waits for one. When the store holds memory, it
    * waits only `RelievedSeconds` for a command, so that it can look at what the host has left.
    * A request, a fault or shutdown wakes it. A timed poll can also end with no command.
    */
  def next(inbox: BlockingQueue[Command]): Option[Command] =
    if store.use.bytes > 0 then Option(inbox.poll(Parking.RelievedSeconds, TimeUnit.SECONDS))
    else Some(inbox.take())

  /** The tuning changed, so parked pages were not written under the schedule that now applies. */
  def unfix(): Unit = store.unfix()

  def close(): Unit = store.close()

  /** A prompt with `salt` arrives. The store learns where the prompt ends, and whether it
    * continues from an earlier prompt (`ParkedStore.arrived`).
    */
  def arrives(salt: String, prompt: Array[Input]): Unit =
    store.arrived(ParkedStore.chain(ParkedStore.seed(of, salt), prompt.length)(prompt(_)).toIndexedSeq)

  /** A pass took `nanos` for the `rows` of its sequences, the number of rows of each. This
    * measures how long reading a page takes, where at least one sequence read a page of its prompt
    * or more. A pass of single rows is decoding, and a pass of few rows is mostly what every pass
    * costs, whatever it reads.
    */
  def read(rows: Iterable[Int], nanos: Long): Unit = if rows.exists(_ >= Rows) then times.read.took(rows.sum.toDouble / Rows, nanos / 1e6)

  /** `session` starts another prompt. `goesOn` says whether the new prompt is the next turn of the
    * conversation that the session holds or got back.
    */
  def begins(session: model.Session, goesOn: Boolean): Unit = ()

  /** The next conversation that begins takes the slot of one of `sessions`. The memory those
    * sessions will need in the store can be reserved before that. Reserving it may hold up passes
    * for `share` of their time.
    */
  def expects(sessions: Iterable[model.Session], share: Double): Unit = ()

  /** Whether the next page parked takes its memory from the host. */
  protected def memory: Option[Double] = times.memory.ms.filter(_ => store.fresh)

  /** Parks what `session` holds, a conversation of `salt`, as far as that pays. A failed copy
    * leaves the conversation unparked and is reported, not thrown: the request that takes the
    * slot is not the one it concerns.
    */
  def park(session: model.Session, salt: String): Unit

  /** Parks what `session` holds, a conversation of the salt its history has. */
  def park(session: model.Session): Unit = park(session, session.history.cacheSalt)

  /** The store for idle sequences whose memory is wanted (`IdleMemory`), whether they came back
    * before or not: whoever gives their memory up has weighed that. The price is the store's
    * (`Parking.pays`).
    */
  val idle: IdleMemory.Host[model.Session] = new IdleMemory.Host[model.Session]:
    private def nanos(step: Parking.PageTime, copying: Double): Double = step.ms.fold(copying)(_ * 1e6)
    def out(copying: Double): Double = nanos(times.out, copying) + (if store.fresh then nanos(times.memory, 0.0) else 0.0)
    def wayBack(session: model.Session, copying: Double): Option[Double] = leaves(session).map(_ * (out(copying) + nanos(times.back, copying)))
    def parkMore(session: model.Session, most: Int): IdleMemory.Copying = Parking.this.parkMore(session, most)

  /** How many pages of an idle sequence go to the store; None where it does not go there. Whole
    * pages go only where that pays. A conversation with states is weighed later, when it is copied.
    */
  protected def leaves(session: model.Session): Option[Int]
  /** As `IdleMemory.Host.parkMore`. */
  protected def parkMore(session: model.Session, most: Int): IdleMemory.Copying

  /** Brings back more of the prompt of `command` than the slot has (the slot keeps `kept` positions
    * of it), and more than `elsewhere`, which is what another slot can give of the prompt (only a
    * model with recurrent state looks at that). Where there is more, the slot's own conversation,
    * with salt `held`, is parked first. Returns how much the slot holds then; None where nothing
    * came back.
    */
  def bringBack(session: model.Session, command: Command, held: String, kept: Int, take: Parking.Take, elsewhere: Int = 0): Option[Int]

  /** Brings back the whole pages the store has of `text` after the ones `session` holds of it,
    * where its pages can be parked. This is for a request that was paused (`SchedulerPool`): its
    * pages went to the store whether its conversation had come back before or not. What does not
    * come back is read again.
    */
  def returns(session: model.Session, text: Array[Input]): Unit = ()

  protected def said(what: String)(error: Throwable): Unit = Console.err.println(s"$what: ${error.getMessage}")
  protected def unparked(error: Throwable): Unit = Console.err.println(Parking.unparked(error))

/** The parking of whole pages, for models whose sequences can continue from any whole page.
  * The pages of a conversation are parked when it has come back before (`arrives`) and a copy
  * pays (`Parking.pays`).
  *
  * @param rows    the model's sequences as they park pages
  * @param returns how often a parked page is taken to come back, where the cost is weighed;
  *                None parks whatever came back
  */
private final class PageParking[M <: Transformer & Singleton](val rows: ParkedRows[M], identity: String, times: Parking.Times = Parking.Times(), returns: Option[Int] = None,
    beginsAnew: Transformer#Session => Unit = _ => ())
    extends Parking[M](identity, times):
  import ParkedStore.{Key, Rows}
  val model: rows.model.type = rows.model
  protected val store: ParkedStore[rows.via.Page] = Parking.store(rows.via)
  protected def pageBytes: Long = rows.via.pageBytes

  /** Whether a copy to the host pays now, by the engine's own times (`Parking.pays`): memory
    * counts when the next page takes it from the host.
    */
  private def pays: Boolean = returns.forall { often =>
    Parking.pays(read = times.read.ms, memory = memory, out = times.out.ms, back = times.back.ms, often)
  }
  private val measured = Parking.Every(Parking.MeasuredSeconds)

  /** Parks the whole pages of what `session` holds, a conversation of `salt` that has come back
    * before (`ParkedStore.cameBack`), as far as they are not parked yet and a copy pays. Where it
    * does not pay, one page more is parked every `Parking.MeasuredSeconds` all the same. That
    * measures its memory and its copy again: a slow copy that was not the rule, or a host that
    * got faster, does not end parking for good. A failed copy leaves the conversation unparked
    * and is reported, not thrown: the request that takes the slot is not the one it concerns.
    */
  def park(session: model.Session, salt: String): Unit = park(session, salt, besides = IndexedSeq.empty)

  private def park(session: model.Session, salt: String, besides: IndexedSeq[Key]): Unit =
    if rows.parks(session) && session.position >= Rows then
      val keys = pagesOf(session, salt)
      if store.cameBack(keys) then
        val most = pageLimit(keys)
        if most > 0 then copied(session, keys.take(most), besides): Unit

  private def pageLimit(keys: IndexedSeq[Key]): Int =
    if pays then keys.length
    else
      // Only start the next interval if there is an unparked page to measure.
      val parked = store.leading(keys.iterator).length
      if parked < keys.length && measured.due() then parked + 1 else 0

  private def pagesOf(session: model.Session, salt: String): IndexedSeq[Key] =
    ParkedStore.chain(ParkedStore.seed(of, salt), session.position)(session.history(_)).toIndexedSeq

  /** Copies the pages `keys` of `session` that are not parked yet, and returns how many of them are parked now. */
  private def copied(session: model.Session, keys: IndexedSeq[Key], besides: IndexedSeq[Key]): Int =
    try
      if session.reservedPositions == 0 && needsCache(keys, besides) then rows.bringCache(session)
      store.park(keys, session.fixedPrefix / Rows, besides)(rows.out(session, _, _))
    catch case NonFatal(error) =>
      unparked(error)
      0

  // Bringing the cache back can park another slot with the same pages. Do it before
  // taking memory for any page we still need to copy.
  private def needsCache(keys: IndexedSeq[Key], besides: IndexedSeq[Key]): Boolean =
    val shared = keys.iterator.zip(besides.iterator).takeWhile(_ == _).length
    val room = budget / pageBytes - (besides.length - shared)
    !store.holds(keys.take(room.min(keys.length).toInt))

  protected def leaves(session: model.Session): Option[Int] = Option.when(rows.parks(session) && session.position >= Rows && pays)(session.position / Rows)
  protected def parkMore(session: model.Session, most: Int): IdleMemory.Copying =
    val keys = pagesOf(session, session.history.cacheSalt)
    val there = store.leading(keys.iterator).length
    if there == keys.length then IdleMemory.Copying.Whole
    else copied(session, keys.take(there + most), IndexedSeq.empty) match
      case now if now <= there      => IdleMemory.Copying.Stuck
      case now if now < keys.length => IdleMemory.Copying.Partly
      case _                        => IdleMemory.Copying.Whole

  override def returns(session: model.Session, text: Array[Input]): Unit =
    if rows.parks(session) && session.position % Rows == 0 then
      // The last input is read in the slot itself, as the last input of a prompt is.
      val keys = ParkedStore.chain(ParkedStore.seed(of, session.history.cacheSalt), text.length - 1)(text(_)).toIndexedSeq
      restore(session, text, keys, None, "the pages of a request that was put aside were not brought back"): Unit

  // Making room can evict pages. ParkedRows asks for them again after reserving the cache,
  // and checks the fixed prefix only after the copies succeed.
  private def restore(session: model.Session, prompt: Array[Input], keys: IndexedSeq[Key], boundary: Option[Int => Int], failure: String): Int =
    val start = session.position
    def pages() =
      val found = store.leading(keys.iterator, fixedOnly = boundary.isDefined)
      found.take(Parking.wholePages(found.length, boundary))
    try rows.back(session, prompt, store.fixedLeading(keys.iterator) * Rows)(pages)
    catch case NonFatal(error) =>
      said(failure)(error)
      session.truncate(start)

  private def rewind(session: model.Session, kept: Int, boundary: Option[Int => Int]): Unit =
    val own = boundary.fold(kept)(_ => kept.min(session.fixedPrefix))
    val from = Parking.wholePages(own / Rows, boundary) * Rows
    if session.truncate(from) != from then session.truncate(0): Unit

  /** Brings back a longer prefix than the slot can keep under this request's schedule. A parked
    * match can be a sibling, even if the slot holds no evidence of its old tail. The pages and
    * their certification are checked again after making room on the device.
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
        rewind(session, kept, boundary)
        restore(session, prompt, keys, boundary, "a parked conversation was not brought back")
      }
      store.asked(back.fold(0)(end => (end - kept).max(0)))
      back

private object Parking:
  /** The message for a conversation that was not parked because of `error`. Rows that wait in
    * host memory next to their slot must come back to the card to be read. If the card then has no
    * memory for their cache (which the cache reports as a context that holds nothing), those rows
    * are lost. The message says that, since nothing is wrong with a prompt.
    */
  def unparked(error: Throwable): String = error match
    case ContextOverflow(_, 0) => "a conversation that waited in host memory is given up: the card has no memory to bring it back, as parking it needs"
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

  /** A restore ends on both a page boundary and a pass boundary, even when neither divides the other. */
  def wholePages(pages: Int, boundary: Option[Int => Int]): Int = boundary.fold(pages) { round =>
    @tailrec def aligned(n: Int): Int =
      val next = round(n * ParkedStore.Rows) / ParkedStore.Rows
      if next == n then n else aligned(next)
    aligned(pages)
  }

  /** How often a parked page is taken to come back: three times, a stated default. A
    * conversation is parked once it has come back, and nobody knows how often it returns after
    * that. Where every turn loses its slot, the pages of conversations of six turns came back
    * 2.4 times each, and those of twelve turns 5.4 times (tokens restored divided by tokens
    * parked). With two returns, a card and host on which a page pays from the third return parks
    * nothing, while parking brings the first token of conversations of twelve turns a quarter
    * sooner (109 ms against 149). With three returns it parks, and over six turns the first token
    * comes 7% later there (85.5 ms against 80).
    */
  val Returns = 3

  /** Whether parking a page pays, in milliseconds per page. `memory` is the time to take its
    * memory from the host where the store has none to use again. `out` is the time to copy it out
    * of a cache, and `back` is the time to copy it back, which happens each of the `returns` times
    * it comes back. These are compared against `read`, the time to read its positions again
    * `returns` times. It counts as paying until a prompt has been read and a page copied out, so
    * the first conversation parked shows what a page costs here. A copy back counts for nothing
    * until a page has come back. The copy out does not tell what the copy back takes: on one host
    * a page goes out in 3.6 ms and comes back in 0.5 ms, and if the copy back were taken to be as
    * slow as the copy out, it would end parking that gains.
    */
  def pays(read: Option[Double], memory: Option[Double], out: Option[Double], back: Option[Double], returns: Double = Returns): Boolean =
    (for reading <- read; copy <- out yield memory.getOrElse(0.0) + copy + returns * back.getOrElse(0.0) <= returns * reading).getOrElse(true)

  /** How often a parked page is taken to come back, for an engine of `options` that weighs what
    * parking costs. That is the engine's own choice: `Returns`, or for a comparison the number in
    * `Messages.ParkedReturnsVariable`, a whole number from 1. None where the engine is told not to
    * adapt to its times: then whatever came back is parked. A value that is not such a number is
    * refused when a model is loaded, whatever the engine parks. A comparison that ran with a value
    * the engine ignored would compare nothing and say otherwise.
    */
  def returns(options: EngineOptions, setting: Option[String] = sys.env.get(Messages.ParkedReturnsVariable)): Option[Int] =
    val often = setting.filter(_.nonEmpty).fold(Returns) { said =>
      said.toIntOption.filter(_ >= 1).getOrElse(throw IllegalArgumentException(s"${Messages.ParkedReturnsVariable} is a whole number from 1, not '$said'"))
    }
    Option.when(options.adapting)(often)

  /** The share of the time of passes that reserving host memory in advance may hold up, while
    * the passes only read prompts. While the passes answer, it is the share of the other copies
    * that nobody asked for (`IdleMemory.Share`).
    */
  val AheadShare = 0.2

  /** How many runs of a step are used to time a page: the last four. */
  val Runs = 4

  /** How often a page is parked at most where a copy does not pay, so that its times are
    * measured again: every ten seconds, a stated default. Where copies were slowest, a page took
    * about 30 ms (docs/design.md). So this costs three thousandths of the time and holds the
    * streams up for that long. Parking that was given up for a slow copy that was not the rule
    * is back again just as soon.
    */
  val MeasuredSeconds = 10

  /** How long a step takes for one page, in milliseconds: the least of its last `Runs` runs. A
    * run that something else held up says nothing about the step, especially the first one, and
    * no run is faster than the step is. It changes with every run, on the scheduler's thread,
    * which is the only thread that asks.
    */
  final class PageTime:
    private var last = Vector.empty[Double]
    def ms: Option[Double] = last.minOption

    /** A run took `ms` for `pages` pages, if it did any. */
    def took(pages: Double, ms: Double): Unit = if pages > 0 then last = (last :+ ms / pages).takeRight(Runs)

    /** Runs `step` and records its time as the time for the `pages` it says it did. */
    def timed[A](pages: A => Int)(step: => A): A =
      val began  = System.nanoTime()
      val result = step
      took(pages(result), (System.nanoTime() - began) / 1e6)
      result

  /** How long a page takes on this host and card, from the engine's own work: taking its memory
    * from the host, copying it out of a cache, copying it back, and reading its positions in a
    * prompt.
    */
  final class Times:
    val memory = PageTime()
    val out    = PageTime()
    val back   = PageTime()
    val read   = PageTime()

  /** The pages of `inner`, with how long its steps take for a page recorded in `times`. Only the
    * steps themselves are timed, not the work around them to make room.
    */
  final class Timed[C](val inner: KvParking[C], times: Times) extends KvParking[C]:
    type Page = inner.Page
    export inner.{pageBytes, budget, free, short}
    def allocate(): Option[Page]                 = times.memory.timed[Option[Page]](_.size)(inner.allocate())
    def out(cache: C, page: Int, to: Page): Unit = times.out.timed[Unit](_ => 1)(inner.out(cache, page, to))
    def in(cache: C, page: Int, from: Page): Unit = times.back.timed[Unit](_ => 1)(inner.in(cache, page, from))

  /** The most often the host is asked what memory it has, so that the store can give back what
    * the host is short of: reading it costs some ten microseconds, a second is soon enough for
    * memory that fills over seconds, and an idle engine wakes for it as often.
    */
  val RelievedSeconds = 1

  /** The owner calls `due` on one thread. It is true on the first call and then once every `seconds`. */
  final class Every(seconds: Int):
    private val next = new AtomicLong(System.nanoTime())
    def due(): Boolean =
      val now = System.nanoTime()
      val due = now >= next.get()
      if due then next.set(now + seconds * 1_000_000_000L)
      due

  /** Why conversations of a looped model are not parked when their context is longer than what
    * most of its layers keep.
    */
  val Ringed = "a model most layers of which keep only a window of a long text"

  /** The parking of `model`'s slots under `options`: None where parking is switched off; otherwise
    * the parking, or why there is none. `drafting` says whether a small model proposes draft tokens.
    */
  def of[M <: Transformer & Singleton](model: M, options: EngineOptions, identity: String, drafting: Boolean, sharing: Boolean,
      beginsAnew: Transformer#Session => Unit = _ => ()): Option[Either[String, Parking[M]]] =
    val often = returns(options)
    Option.when(!options.parkedBytes.contains(0L)) {
      // A parked page holds the rows of every layer at its positions, and a ring holds only the last
      // of those positions.
      val ringed = Option.when(ParkedStates.ringed(model, options.contextSize))(Parking.Ringed)
      val refusal = options.parkingUnmet(model.config, drafting, sharing).headOption
        .orElse(model.placement.map(_ => "KV split between processor and card"))
        .orElse(ringed)
      refusal match
        case Some(reason) => Left(reason)
        case None if Fork.possible(model) =>
          model.backend.stateParking(ParkedStates.shape(model, options.contextSize), ParkedStates.reading(model), options.parkedBytes).map(stateful[M](model, identity, often, beginsAnew))
        case None =>
          model.backend.kvParking(model.config.kvWidths.toIndexedSeq, options.parkedBytes).map(weighing[M](model, identity, often, beginsAnew))
    }

  /** The parking of `model`'s slots by `via`. It weighs what a page costs for `returns` returns,
    * using the times of `via`'s steps. None parks whatever came back.
    */
  def weighing[M <: Transformer & Singleton](model: M, identity: String, returns: Option[Int], beginsAnew: Transformer#Session => Unit = _ => ())(via: KvParking[model.backend.KvCache]): Parking[M] =
    val times = Times()
    PageParking[M](ParkedRows[M](model)(Timed(via, times)), identity, times, returns, beginsAnew)

  /** The same for a model with recurrent state. */
  def stateful[M <: Transformer & Singleton](model: M, identity: String, returns: Option[Int], beginsAnew: Transformer#Session => Unit = _ => ())(via: StateParking[model.backend.KvCache, model.backend.Memory]): Parking[M] =
    val times = Times()
    StatefulParking[M](ParkedStates[M](model)(StatefulParking.Timed(via, times)), identity, times, returns, beginsAnew)
