package scallama

import scallama.backend.KvParking
import scallama.model.{Input, ParkedRows, Transformer}
import scala.util.Try
import scala.util.control.NonFatal

/** Parks what the slots of a scheduler lose and brings it back (docs/design.md, "Parked
  * conversations"): before a slot's history is written over or given up, its whole pages go
  * to the store where the conversation has come back before (`arrives`) and a copy pays
  * (`Parking.pays`), and a prompt that begins with pages the store has gets them copied into
  * its slot instead of reading them again. All of it happens on the scheduler's thread,
  * between passes.
  *
  * @param rows     the model's sequences as they park pages, and how the pages are copied
  *                 out of the caches of its backend and back
  * @param identity what the keys and values are of, beside the layout and format of the
  *                 cache that are added here: the weights. Pages are only ever found under
  *                 the identity they were parked with.
  * @param times    what a page takes here, which the steps of `rows` keep (`Parking.Timed`)
  *                 where the cost of parking is weighed
  * @param returns  how often a parked page is taken to come back where the cost is weighed;
  *                 None parks whatever came back
  */
private final class Parking[M <: Transformer & Singleton](val rows: ParkedRows[M], identity: String, val times: Parking.Times = Parking.Times(),
    returns: Option[Int] = None):
  import ParkedStore.Rows
  import rows.{model, via}

  private val store = ParkedStore[via.Page](via.pageBytes, via.budget, new ParkedStore.Host[via.Page]:
    def allocate(bytes: Long): Option[via.Page] = via.allocate()
    def free(page: via.Page): Unit              = via.free(page)
    def short: Long                             = via.short
  )
  private val of = s"$identity|${model.backend.kvFormat}|${model.config.kvWidths.mkString(",")}|${via.pageBytes}"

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

  /** Whether a copy to the host pays now, by the engine's own times (`Parking.pays`): the
    * memory counts where the next page takes it from the host.
    */
  private def pays: Boolean = returns.forall { often =>
    Parking.pays(read = times.read.ms, memory = times.memory.ms.filter(_ => store.fresh), out = times.out.ms, back = times.back.ms, often)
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
  def park(session: model.Session, salt: String, besides: IndexedSeq[ParkedStore.Key] = IndexedSeq.empty): Unit =
    if rows.parks(session) && session.position >= Rows then
      val keys = ParkedStore.chain(ParkedStore.seed(of, salt), session.position)(session.history(_)).toIndexedSeq
      if store.cameBack(keys) then
        // (The page to measure is asked for only where the conversation has one that is not parked.)
        def one = Some(store.leading(keys.iterator).length + 1).filter(_ <= keys.length && measured.due())
        val most = if pays then keys.length else one.getOrElse(0)
        if most > 0 then
          Try(store.park(keys.take(most), session.fixedPrefix / Rows, besides)(rows.out(session, _, _))).recover { case NonFatal(error) =>
            Console.err.println(s"a conversation was not parked: ${error.getMessage}")
          }: Unit

  /** Parks what `session` holds, a conversation of the salt its history has. */
  def park(session: model.Session): Unit = park(session, session.history.cacheSalt)

  /** Bring back a longer prefix than the slot can keep under this request's schedule.
    * A parked match can be a sibling, even if the slot holds no evidence of its old tail.
    * Recheck the pages and their certification after making room on the device.
    */
  def bringBack(session: model.Session, command: Command, held: String, kept: Int, take: Parking.Take): Option[Int] =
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
          Console.err.println(s"a parked conversation was not brought back: ${error.getMessage}")
          session.truncate(start)
        }.get
      }
      store.asked(back.fold(0)(end => (end - kept).max(0)))
      back

private object Parking:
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
  def pays(read: Option[Double], memory: Option[Double], out: Option[Double], back: Option[Double], returns: Int = Returns): Boolean =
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

  /** The parking of `model`'s slots under `options`: None where it is switched off, else the
    * parking or why there is none. `drafting` says whether a small model drafts ahead.
    */
  def of[M <: Transformer & Singleton](model: M, options: EngineOptions, identity: String, drafting: Boolean, sharing: Boolean): Option[Either[String, Parking[M]]] =
    val often = returns(options)
    Option.when(!options.parkedBytes.contains(0L)) {
      (options.parkingUnmet(model.config, drafting, sharing).headOption.orElse(model.placement.map(_ => "KV split between processor and card"))).toLeft(()).flatMap { _ =>
        model.backend.kvParking(model.config.kvWidths.toIndexedSeq, options.parkedBytes).map(weighing[M](model, identity, often))
      }
    }

  /** The parking of `model`'s slots by `via` that weighs what a page costs for `returns`
    * returns, by the times it takes of `via`'s steps; None parks whatever came back.
    */
  def weighing[M <: Transformer & Singleton](model: M, identity: String, returns: Option[Int])(via: KvParking[model.backend.KvCache]): Parking[M] =
    val times = Times()
    new Parking[M](ParkedRows[M](model)(Timed(via, times)), identity, times, returns)
