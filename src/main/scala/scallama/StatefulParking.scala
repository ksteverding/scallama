package scallama

import scallama.backend.StateParking
import scallama.backend.StateParking.Rows as Held
import scallama.model.{Input, ParkedStates, Transformer}
import scala.collection.mutable
import scala.util.Try
import scala.util.control.NonFatal
import java.util.concurrent.atomic.AtomicLong

/** The parking of conversations of a model with recurrent state (docs/design.md, "Parked
  * conversations"). Such a model can continue only from a state it has kept, so the states go
  * to the store next to the whole pages. Each state is a chain of pages of its own. Its key
  * comes from the whole pages before it and from the inputs after those pages. Conversations
  * that begin alike share those pages and states. A prompt gets back the deepest state of its
  * text for which the store has every page.
  *
  * Reading a prompt again takes such a model far longer than the copy does. So a conversation
  * is parked the first time it loses its slot, when that pays, even though few
  * conversations come back (`StatefulParking.Seldom`).
  *
  * @param returns how often a conversation that has come back is taken to come back again;
  *                None parks every conversation that loses its slot
  */
private final class StatefulParking[M <: Transformer & Singleton](val rows: ParkedStates[M], identity: String, times: Parking.Times, returns: Option[Int],
    beginsAnew: Transformer#Session => Unit = _ => ())
    extends Parking[M](identity, times):
  import ParkedStore.{Key, Rows}
  val model: rows.model.type = rows.model
  protected val store: ParkedStore[rows.via.Page] = Parking.store(rows.via)
  protected def pageBytes: Long = rows.via.pageBytes

  /** A state in the store: how many inputs lie before it, and the pages that hold it. */
  private final case class State(at: Int, keys: IndexedSeq[Key])
  /** For each whole page, by its key: the numbers of inputs after it at which states were
    * parked. States before the first whole page are kept under the seed.
    */
  private val behind = Lru[Key, Set[Int]](ParkedStore.Ends)

  private def before(seed: Key, pages: IndexedSeq[Key], at: Int): Key = if at < Rows then seed else pages(at / Rows - 1)

  /** The state after the first `at` inputs of a text whose whole pages have the keys `pages`
    * after `seed`. None where anything other than tokens comes before it.
    */
  private def stateAt(seed: Key, pages: IndexedSeq[Key], at: Int)(input: Int => Input): Option[State] =
    Option.when(at / Rows <= pages.length)((at / Rows * Rows until at).map(input))
      .flatMap(ParkedStore.state(before(seed, pages, at), _, rows.via.pages(at))).map(State(at, _))

  private val measured = Parking.Every(Parking.MeasuredSeconds)

  // The slots whose conversations have come back, either in their slot or from the store.
  // The store itself sees that only when a turn is longer than a page.
  private val returned = mutable.WeakHashMap.empty[model.Session, Boolean]
  override def begins(session: model.Session, goesOn: Boolean): Unit = returned(session) = goesOn

  /** Whether copying `copies` pages pays, when that saves reading `text` pages again. The time
    * to come back includes the `text` pages and the pages of a state. Until a prompt that has a
    * page has been read, only answers have been read, and the time reading takes is unknown.
    */
  private def pays(copies: Int, text: Double, state: Int, cameBack: Boolean): Boolean = returns.forall { often =>
    times.read.ms.isDefined && Parking.pays(times.read.ms, memory.map(_ * copies / text), times.out.ms.map(_ * copies / text), times.back.ms.map(_ * (text + state) / text),
      if cameBack then often else StatefulParking.Seldom)
  }

  /** What the store should hold for a conversation. This is the whole pages before its
    * deepest state, and its states, with the deepest state last.
    */
  private final case class Leaving(seed: Key, pages: IndexedSeq[Key], states: Seq[State], cameBack: Boolean):
    def there: Int         = store.leading(pages.iterator).length
    def absent: Seq[State] = states.filterNot(state => store.holds(state.keys))
    /** How many pages the store lacks. */
    def lacking: Int       = pages.length - there + absent.map(_.keys.length).sum

  /** None where `session` has no state worth host memory. */
  private def leaving(session: model.Session, salt: String): Option[Leaving] =
    val seed   = ParkedStore.seed(of, salt)
    val whole  = ParkedStore.chain(seed, session.position)(session.history(_)).toIndexedSeq
    val states = rows.places(session, Job.LeastGain).flatMap(at => stateAt(seed, whole, at)(session.history(_)))
    states.lastOption.filter(_.at >= Job.LeastGain).map { last =>
      Leaving(seed, whole.take(last.at / Rows), states, returned.getOrElse(session, false) || store.cameBack(whole))
    }

  def park(session: model.Session, salt: String): Unit = park(session, salt, besides = IndexedSeq.empty)
  private def park(session: model.Session, salt: String, besides: IndexedSeq[Key]): Unit =
    leaving(session, salt).filter(_.lacking > 0).foreach(copied(session, _, Int.MaxValue, besides))

  protected def leaves(session: model.Session): Option[Int] =
    Option.when(session.position >= Job.LeastGain)(session.position / Rows + rows.via.pages(session.position))
  protected def parkMore(session: model.Session, most: Int): IdleMemory.Copying =
    leaving(session, session.history.cacheSalt).fold(IdleMemory.Copying.Stuck) { conversation =>
      val before = conversation.lacking
      if before > 0 then copied(session, conversation, most, IndexedSeq.empty)
      conversation.lacking match
        case 0 if conversation.states.last.at == session.position => IdleMemory.Copying.Whole
        case after if after > 0 && after < before                 => IdleMemory.Copying.Partly
        case _                                                    => IdleMemory.Copying.Stuck
    }

  /** Only for conversations whose parking pays when the time to take the memory is counted.
    * Taking that memory holds up the passes, whoever takes it.
    */
  override def expects(sessions: Iterable[model.Session], share: Double): Unit =
    val pages = sessions.iterator.filter(_.position >= Job.LeastGain).map { session =>
      val (text, states) = (session.position / Rows, rows.places(session, Job.LeastGain).map(rows.via.pages))
      if states.nonEmpty && pays(text + states.sum, text, states.last, returned.getOrElse(session, false)) then text + states.sum else 0
    }
    store.stock(pages.sum)(rows.via.ahead(_, share).pages)
  override protected def memory: Option[Double] = times.memory.ms.filter(_ => store.grows)
  override def close(): Unit =
    rows.via.close()
    super.close()

  /** Copies what the store lacks of a conversation, where that pays. It copies up to `most`
    * of the conversation's whole pages, and once those are there, its states, each one whole.
    * @param besides pages of another conversation that stay in the store
    */
  private def copied(session: model.Session, conversation: Leaving, most: Int, besides: IndexedSeq[Key]): Unit =
    import conversation.{absent, cameBack, pages, seed, states}
    val last = states.last
    def all = pays(conversation.lacking, last.at.toDouble / Rows, last.keys.length, cameBack)
    def copy(): Unit =
      val (there, missing, whole) = (conversation.there, absent, all)
      try
        val more = if whole then most.min(pages.length - there) else 1
        val kept = store.park(pages.take(there + more), besides = besides)(rows.out(session, _, _))
        // The deepest state first: it is the one the conversation itself continues from.
        if whole then missing.reverseIterator.filter(_.at / Rows <= kept).foldLeft(most - (kept - there)) { (left, state) =>
          if left > 0 then put(session, seed, pages, state, besides ++ pages)
          left - state.keys.length
        }: Unit
        rows.via.finish()
      catch case NonFatal(error) =>
        rows.via.abandon(error)
        store.drop(pages.drop(there) ++ missing.flatMap(_.keys))
        unparked(error)
      // A state is of no use without the pages before it, so those pages are the last to make room.
      states.foreach(state => store.leading(state.keys.iterator))
      store.leading(pages.iterator): Unit
    // Where a copy does not pay, one page is still parked now and then. That measures the
    // copy again. No cache comes back to the device for that.
    if conversation.lacking > 0 && (all || (conversation.there < pages.length && session.reservedPositions > 0 && measured.due())) then
      // The cache comes back before the store keeps any of its pages. So a shortage that the
      // cache meets cannot park another slot into these pages. That slot's pages may include
      // some of these pages. What is in the store is asked again after the cache has come back.
      try
        rows.bringCache(session)
        if conversation.lacking > 0 then copy()
      catch case NonFatal(error) => unparked(error)

  /** Copies `state` of `session` to the store, whole or not at all. */
  private def put(session: model.Session, seed: Key, pages: IndexedSeq[Key], state: State, besides: IndexedSeq[Key]): Unit =
    store.drop(state.keys)
    val to = mutable.ArrayBuffer.empty[rows.via.Page]
    if store.park(state.keys, besides = besides)((_, page) => to += page) < state.keys.length then store.drop(state.keys)
    else
      rows.out(session, state.at, to.toIndexedSeq)
      val key = before(seed, pages, state.at)
      behind.put(key, behind.get(key).getOrElse(Set.empty) + state.at % Rows)

  /** The deepest state that can come back and lies more than `floor` and at most `limit`
    * inputs into `prompt`, with the keys of the whole pages before it.
    */
  private def find(seed: Key, prompt: Array[Input], floor: Int, limit: Int): Option[(IndexedSeq[Key], State)] =
    val pages = ParkedStore.chain(seed, limit)(prompt(_)).toIndexedSeq
    val found = for
      page  <- store.leading(pages.iterator).length to floor / Rows by -1
      after <- behind.get(before(seed, pages, page * Rows)).toSeq.flatMap(_.toSeq.sorted.reverse)
      at     = page * Rows + after if at > floor && at <= limit
      state <- stateAt(seed, pages, at)(prompt(_)) if store.holds(state.keys)
    yield pages.take(page) -> state
    found.headOption

  def bringBack(session: model.Session, command: Command, held: String, kept: Int, take: Parking.Take, elsewhere: Int): Option[Int] =
    val prompt = command.inputs
    val own    = rows.goesOnFrom(session, kept)
    val floor  = own.max(elsewhere)
    if !command.continues || command.aloud || prompt.length > session.contextSize || prompt.length - 1 - floor < Job.LeastGain then None
    else
      val back = find(ParkedStore.seed(of, CacheSalt.saltOf(command)), prompt, floor, prompt.length - 1).flatMap { (pages, state) =>
        beginsAnew(session)
        park(session, held, besides = pages ++ state.keys)
        val from = session.truncate(own)
        // Making room for the prompt on the device can take another slot's memory. That
        // slot's conversation is parked then, so what is in the store now counts.
        def parked = Option((store.leading(pages.iterator), store.leading(state.keys.iterator))).filter((p, s) => p.length == pages.length && s.length == state.keys.length)
        Try(rows.back(session, prompt, state.at)(parked)).recover { case NonFatal(error) =>
          said("a parked conversation was not brought back")(error)
          session.truncate(from)
        }.toOption
      }
      store.asked(back.fold(0)(end => (end - floor).max(0)))
      back

private object StatefulParking:
  /** How often the engine takes a conversation that never came back to come back. This is
    * one in eight, a stated default. Nobody knows before the first time whether an agent or
    * a person will continue.
    */
  val Seldom = 0.125

  /** The pages of `inner`, with the time its copies take recorded in `times`. Copies are
    * queued, so their time is known only when they are done. That time is shared among the
    * pages copied in the same direction since the last time.
    */
  final class Timed[C, S](val inner: StateParking[C, S], times: Parking.Times) extends StateParking[C, S]:
    type Page = inner.Page
    private val pagesOut, pagesBack, nanos = new java.util.concurrent.atomic.AtomicLong
    private def queue(count: AtomicLong, pages: Int)(copy: => Unit): Unit =
      count.addAndGet(pages): Unit
      timed(copy)
    private def timed(copy: => Unit): Unit =
      val began = System.nanoTime()
      copy
      nanos.addAndGet(System.nanoTime() - began): Unit

    def pageBytes: Long          = inner.pageBytes
    def budget: Long             = inner.budget
    def pages(position: Int): Int = inner.pages(position)
    def allocate(): Option[Page] = times.memory.timed[Option[Page]](_.size)(inner.allocate())
    def free(page: Page): Unit   = inner.free(page)
    def short: Long              = inner.short
    def out(rows: Held[C, S], page: Int, to: Page): Unit  = queue(pagesOut, 1)(inner.out(rows, page, to))
    def in(rows: Held[C, S], page: Int, from: Page): Unit = queue(pagesBack, 1)(inner.in(rows, page, from))
    def out(rows: Held[C, S], state: S, position: Int, to: IndexedSeq[Page]): Unit  = queue(pagesOut, to.length)(inner.out(rows, state, position, to))
    def in(rows: Held[C, S], state: S, position: Int, from: IndexedSeq[Page]): Unit = queue(pagesBack, from.length)(inner.in(rows, state, position, from))
    override def ahead(pages: Int, share: Double): StateParking.Ahead[Page] =
      val taken = inner.ahead(pages, share)
      times.memory.took(taken.pages.length, taken.nanos / 1e6)
      taken
    override def close(): Unit = inner.close()
    def finish(): Unit =
      timed(inner.finish())
      val ms = nanos.getAndSet(0) / 1e6
      for (count, time) <- Seq(pagesOut -> times.out, pagesBack -> times.back) do time.took(count.getAndSet(0).toDouble, ms)
