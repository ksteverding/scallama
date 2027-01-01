package scallama.model

import scallama.backend.{Backend, Closing, KeptAfter, KvLayout, KvLost, MemoryFault, MemorySize, Releasable, Span, Spilled, WindowRows}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}
import scala.collection.mutable

private[model] final case class ConvTail(end: Int, values: Array[Float])

/** Each convolution keeps the last rows it read for this sequence. A pass replaces a tail
  * with a fresh array, so marks can share the old arrays.
  */
private[model] final class ConvTails:
  private val bySlot = mutable.Map.empty[Int, ConvTail]
  def before(slot: Int, span: Span): Option[ConvTail] = bySlot.get(slot).filter(_.end == span.pos0)
  def keep(slot: Int, end: Int, values: Array[Float]): Unit = bySlot(slot) = ConvTail(end, values)
  def snapshot: Map[Int, ConvTail] = bySlot.toMap
  def clear(): Unit = bySlot.clear()
  /** Goes back to `saved`. A slot that is not in it has no tail afterwards. */
  def restore(saved: Map[Int, ConvTail]): Unit =
    bySlot.clear()
    bySlot ++= saved: Unit

/** What the layers remember at a mark of a text, kept so that a sequence can go back to it. It is not
  * written again, and every sequence that can go back to it holds it. It also holds the `rows` that layers
  * with a window read from positions before the mark, from the moment a sequence that holds the mark is
  * about to write over them in its rings.
  */
private final class Kept[S, R <: AutoCloseable](val state: S):
  private val holders = AtomicInteger(1)
  private val window  = AtomicReference(Option.empty[R])
  def held(): Kept[S, R] = { holders.incrementAndGet(); this }
  /** Releases one holder. If that was the last holder, returns the state and gives up its rows here. */
  def letGo(): Option[S] = Option.when(holders.decrementAndGet() == 0) {
    window.getAndSet(None).foreach(_.close())
    state
  }
  def rows: Option[R] = window.get()
  def keep(rows: R): Unit = window.getAndSet(Some(rows)).foreach(_.close())

/** Each sequence has its own live state, index and marks. The engine thread updates them.
  * Sequences can share a marked state until its last holder lets it go.
  *
  * @param cached the layout of the sequence's whole context and its cache. Where layers keep a ring of the
  *               positions their window reads, a mark the sequence goes back to keeps what the rings held
  *               before it (`passing`).
  */
private[model] final class LayerMemory[B <: Backend & Singleton](val backend: B, config: ModelConfig, context: Int = 0, first: Int = 0)(
    cached: Option[(KvLayout, () => backend.KvCache)] = None, hostStates: Option[HostStates[backend.Memory]] = None) extends SessionCache.CacheExtra:
  private val rings = cached.filter((layout, _) => layout.compact)
  /** The indexer's keys of a sequence that may grow beyond what attention reads whole (`Indexing`).
    * They have room for as many positions as the cache has. They grow with it and leave the device
    * with it.
    */
  private enum Index:
    case Here(positions: Int, memory: backend.Memory)
    case Away(host: Option[Spilled[MemorySize, backend.Memory]])
  private def sized(positions: Int) = config.indexMemory(context, positions)
  private val indexed = new AtomicReference(
    sized(first).filter(_ => backend.choosesBlocks).map(size => Index.Here(first, backend.memory(config.recurrent.count(!_), size)): Index))
  def index: Option[backend.Memory] = indexed.get().collect { case Index.Here(_, memory) => memory }

  /** Where there is no memory for a larger index, the index stays as it is. */
  def room(positions: Int): Boolean =
    def larger(make: MemorySize => backend.Memory): Option[backend.Memory] =
      try sized(positions).map(size => backend.allocatingState(make(size)))
      catch case error if MemoryFault.allocationFailed(error) => None
    indexed.get() match
      case None => true
      case Some(Index.Here(held, _)) if held >= positions => true
      case Some(Index.Here(_, memory)) =>
        larger(backend.memory(config.recurrent.count(!_), _)) match
          case None => false
          case Some(more) =>
            Closing.constructing { take =>
              backend.remember(memory, take(more)(backend.releaseMemory))
              indexed.set(Some(Index.Here(positions, more)))
            }
            backend.releaseMemory(memory)
            true
      case Some(Index.Away(host)) =>
        larger(size => host.fold(backend.memory(config.recurrent.count(!_), size))(_.back(size))) match
          case None => false
          case Some(more) =>
            indexed.set(Some(Index.Here(positions, more)))
            true

  def spill(rows: Int): Unit = if rows == 0 then
    if hostStates.isEmpty then
      val unused = spare.toVector
      spare.clear()
      unused.foreach(backend.releaseMemory)
    indexed.set(if releaseIndex() then Some(Index.Away(None)) else None)
  else
    try
      for
        case Index.Here(_, memory) <- indexed.get()
        part <- sized(rows)
        host <- backend.stowMemory(memory, part)
      do indexed.set(Some(Index.Away(Some(host))))
    catch case lost: KvLost =>
      indexed.set(Some(Index.Away(None)))
      throw lost

  def stowedBytes: Long = indexed.get() match
    case Some(Index.Away(Some(host))) => host.bytes
    case _ => 0L

  /** Gives back what the index holds, here or on the host. Returns whether the sequence uses an index. */
  private def releaseIndex(): Boolean = indexed.getAndSet(None) match
    case None => false
    case Some(Index.Here(_, memory)) =>
      backend.releaseMemory(memory)
      true
    case Some(Index.Away(host)) =>
      host.foreach(_.close())
      true

  private def fresh(size: MemorySize): backend.Memory =
    val state = backend.memory(config.recurrent.count(identity), size)
    hostStates.foreach(_.add(state))
    state
  private def discard(state: backend.Memory): Unit =
    hostStates.foreach(_.remove(state))
    backend.releaseMemory(state)
  private def remember(from: backend.Memory, to: backend.Memory): Unit =
    backend.remember(from, to)
    hostStates.foreach(_.remember(from, to))
  private def clear(state: backend.Memory): Unit =
    backend.clear(state)
    hostStates.foreach(_.clear(state))
  private val size = Indexing.state(config, context)
  private val owned = new AtomicReference(size.map(fresh))
  def live: Option[backend.Memory] = owned.get()
  // A rewind or a failed pass can leave the live memory at a later position than the last mark.
  private var ahead = false
  val tails = config.conv.map(_ => ConvTails())

  private type Rows = WindowRows[backend.KvCache]
  private type Held = Kept[backend.Memory, Rows]
  /** A rewind can use either kind of checkpoint. Only a mark owns a share of the memory. */
  private sealed abstract class Checkpoint(final val at: Int, final val state: backend.Memory, final val tails: Map[Int, ConvTail]):
    def rows: Option[Rows]
  private final class Mark(at: Int, val kept: Held, tails: Map[Int, ConvTail]) extends Checkpoint(at, kept.state, tails):
    def rows: Option[Rows] = kept.rows

  /** Borrowed until the check is decided. It can neither be shared nor released by the sequence. */
  private final class Checked(at: Int, state: backend.Memory) extends Checkpoint(at, state, Map.empty):
    def rows: Option[Rows] = None

  private val marks = mutable.ArrayBuffer.empty[Mark]
  /** A spare for the next mark. A split keeps all its spares from the start (`reserveMarks`). */
  private val spare = mutable.ArrayBuffer.empty[backend.Memory]
  private def addSpare(shape: MemorySize): Unit = spare += backend.allocatingState(fresh(shape)): Unit

  /** A split slot must not ask for device memory after readiness. Even with all marks held,
    * a pass can need one more state before it is known which mark it replaces.
    */
  def reserveMarks(): Unit = for shape <- size if hostStates.nonEmpty do
    for _ <- marks.length + spare.length until Transformer.MaxMarks + 1 do addSpare(shape)

  /** The marks of a check whose proposals are being decided. Their positions come after every mark. */
  private val checked = mutable.ArrayBuffer.empty[Checked]

  /** The first mark from which the sequence can continue with what its rings hold. A pass that wraps
    * the rings moves it forward (`passing`), and the rows that a mark kept bring it back (`restore`).
    * Marks before it have kept their rows.
    */
  private var floor = 0

  private def last: Option[Checkpoint] = checked.lastOption.orElse(marks.lastOption)
  def lastMark: Int = last.fold(0)(_.at)
  /** The last mark within the first `end` positions. */
  def markWithin(end: Int): Int = marks.reverseIterator.map(_.at).find(_ <= end).getOrElse(0)

  /** Gives up `gone`: a state that no other sequence holds becomes this sequence's spare, or goes back to
    * the backend.
    */
  private def letGo(gone: Iterable[Mark]): Unit =
    val free = gone.flatMap(_.kept.letGo()).toVector
    val kept = if hostStates.isDefined then free else free.take(1 - spare.length)
    // A pass may already have written the new mark into the last spare.
    spare.prependAll(kept)
    Closing.inOrder(free.drop(kept.length).map(state => () => discard(state))*)

  /** Continues from the marks `other` has made within the first `end` positions, which both sequences hold
    * from then on. Nothing is copied: what this sequence remembers itself comes from the last of them
    * (`restore`).
    */
  def adopt(other: LayerMemory[backend.type], end: Int): Unit =
    require(marks.isEmpty, "a sequence takes over the places of another before it has its own")
    marks ++= other.marks.iterator.takeWhile(_.at <= end).map(mark => new Mark(mark.at, mark.kept.held(), mark.tails))
    // A sequence that never wrapped its rings holds every row where its position says, and so does the copy
    // of its first rows. Of one that did wrap its rings, a ring's rows are no copy of anything: the marks
    // bring their own (`sharesMarks`).
    floor = if other.floor == 0 then 0 else Int.MaxValue

  /** Whether `mark` has the rows that a sequence reads from the rings at that mark, or takes them now
    * from `cache`, which still holds them.
    */
  private def keeps(mark: Mark, cache: => backend.KvCache): Boolean =
    if mark.kept.rows.nonEmpty then true
    else backend.windowRows(cache, mark.at) match
      case None => false
      case Some(rows) =>
        mark.kept.keep(rows)
        true

  /** Whether another sequence can begin with the marks within the first `end` positions (`adopt`). If this
    * sequence has wrapped its rings, those marks keep what they read from the rings; marks that have not
    * kept it yet take it now.
    */
  def sharesMarks(end: Int): Boolean = rings match
    case Some((_, cache)) if floor != 0 =>
      marks.iterator.takeWhile(_.at <= end).forall(keeps(_, cache()))
    case _ => true

  /** A pass of `rows` rows from `end` is about to be written: the sequence remembers again what it did at
    * the mark it went back to (`restore`). Where the pass wraps a ring, marks that would lose what they
    * read from it keep those rows first; a mark that finds no memory for them is no longer a mark.
    */
  def passing(end: Int, rows: Int, history: SessionHistory): Unit =
    restore()
    for (layout, cache) <- rings do
      val next = layout.rewindFloor(end + rows)
      if next > floor then
        val gone = marks.iterator.filter(mark => mark.at < next && !keeps(mark, cache())).toVector
        marks --= gone
        gone.foreach(mark => history.forgetMark(mark.at))
        letGo(gone)
        floor = next

  def keepMarks(keep: Int): Unit =
    checked.takeInPlace(checked.count(_.at <= keep)): Unit
    val (retained, gone) = marks.toSeq.partition(_.at <= keep)
    marks.takeInPlace(retained.size)
    letGo(gone)

  /** Goes back to the last mark: what the sequence remembers becomes that mark's state again before it
    * reads on (`restore`). Returns the mark's position.
    */
  def windBack(): WoundBack =
    ahead = true
    WoundBack.to(lastMark)

  def restore(): Unit = if ahead then
    for state <- live do last.fold(clear(state))(m => remember(m.state, state))
    // What the rings held before the mark is still there, or the mark has kept it. A sequence that begins
    // anew reads none.
    for (_, cache) <- rings do last match
      case Some(mark) if mark.at < floor =>
        mark.rows.getOrElse(throw IllegalStateException(s"the rows before ${mark.at} were written over and not kept")).into(cache())
        floor = mark.at
      case None => floor = 0
      case _    => ()
    tails.foreach(_.restore(last.fold(Map.empty)(_.tails)))
    ahead = false

  def mark(position: Int, history: SessionHistory): Unit = for state <- live if !marks.lastOption.exists(_.at == position) do
    restore()
    keep(position, history, tails.fold(Map.empty[Int, ConvTail])(_.snapshot))(remember(state, _))

  /** Marks `position`, after every other mark, with a state that `write` makes: one that comes from
    * somewhere else than the sequence.
    */
  def bring(position: Int, history: SessionHistory)(write: backend.Memory => Unit): Unit =
    require(position > lastMark, s"a state at $position behind the mark at $lastMark")
    keep(position, history, Map.empty)(write)

  /** Marks `position`, which a pass has read past: the pass left the state there in `spareState`. */
  def marked(position: Int, history: SessionHistory): Unit = bring(position, history)(_ => ())

  private def keep(position: Int, history: SessionHistory, tails: Map[Int, ConvTail])(write: backend.Memory => Unit): Unit = for shape <- size do
    require(position >= floor, s"a place at $position, where the rings hold what is read from $floor on")
    if marks.length == Transformer.MaxMarks then
      // The ends of old turns go. The first marks are what other conversations share.
      val dropped = marks.remove(marks.length - 2)
      history.forgetMark(dropped.at)
      letGo(Some(dropped))
    // Outside the scheduler a split session can still need a spare. It owns both parts of
    // that state even if the write fails.
    if hostStates.isDefined && spare.isEmpty then addSpare(shape)
    val made = backend.allocatingState {
      val to = spare.lastOption.getOrElse(fresh(shape))
      write(to)
      to
    }
    if spare.nonEmpty then spare.remove(spare.length - 1): Unit
    marks += new Mark(position, new Held(made), tails)

  /** What is remembered at `position`, where that position is marked, or at `end`, where the sequence
    * stands. With proposals that are not decided, it does not stand at `end` yet, and the marks of their
    * check belong to nobody else.
    */
  def at(position: Int, end: Int): Option[backend.Memory] =
    marks.find(_.at == position).map(_.state).orElse(live.filter(_ => position == end && !ahead && !undecided))
  /** The positions of the marks, in their order. */
  def places: Seq[Int] = marks.iterator.map(_.at).toSeq

  /** A pass from `start` that checks proposals can lose any of them. It left the state after some of its
    * rows in `lent`: states to go back to, in addition to the marks, until the proposals are decided
    * (`settle`). They are published here once the pass has written the state of every layer.
    */
  def checkedFrom(start: Int, lent: Vector[KeptAfter[backend.Memory]]): Unit =
    checked ++= lent.map(kept => new Checked(start + kept.rows, kept.state)): Unit

  def undecided: Boolean = checked.nonEmpty
  def settle(): Unit = checked.clear()

  /** A state for the check of one proposal, which the sequence keeps for the next check. */
  def spareState: backend.Memory =
    if spare.isEmpty then
      try addSpare(size.get)
      catch case error if MemoryFault.allocationFailed(error) => throw VerificationShortage(error)
    spare.last

  /** Whether there is memory for one more mark, which the sequence then has as its spare. */
  def roomForMark(): Boolean =
    try { spareState; true }
    catch case _: VerificationShortage => false

  def release(): Unit =
    val states = (owned.getAndSet(None).iterator ++ marks.iterator.flatMap(_.kept.letGo()) ++ spare.iterator).toVector
    marks.clear()
    checked.clear()
    spare.clear()
    tails.foreach(_.clear())
    Closing.inOrder(states.map(state => () => discard(state)) :+ (() => releaseIndex(): Unit)*)

/** The states that a check of proposals leaves, holding what the layers remember after some of its rows.
  * Only one sequence at a time has proposals checked, and they are decided before the next pass, so all
  * sequences share these.
  *
  * A state of Qwen4 is 66 MB, so a check of any length has two: one after the token before the first
  * proposal, from which the sequence continues if that proposal is wrong, and one half-way through the
  * proposals. Tokens that were right beyond such a mark are read again with the next pass
  * (`Steps.checked`). With recorded answers and draft lengths of up to seven, this lost less than 1%
  * compared with a state for every row.
  */
private[model] final class CheckStates[B <: Backend & Singleton](val backend: B, config: ModelConfig)(host: Option[HostStates[backend.Memory]]):
  private type States = Releasable[Vector[backend.Memory]]

  /** The engine thread lends the states to a check. Even a shortage during that pass
    * cannot reclaim them before the decision.
    */
  private enum Held:
    /** Nothing yet: the memory is taken when it is first wanted. */
    case Untaken
    case Available(of: States, size: Option[MemorySize])
    case Lent(of: States, size: Option[MemorySize])
    /** Given back or refused. */
    case Gone
  private var held: Held = Held.Untaken

  private val plain = config.memory
  private lazy val indexed = Indexing.state(config, Int.MaxValue)
  private def shape(context: Int) = if config.choosesBlocks(context) then indexed else plain

  /** Takes their memory now, so that no check has to find it. */
  def prepare(): Vector[backend.Memory] = take(plain).value

  /** Sessions on opposite sides of the indexer's budget have different histories. */
  private def take(size: Option[MemorySize]): States = held match
    case Held.Available(of, before) if size == before => of
    case Held.Lent(of, before) =>
      if size == before then of else throw IllegalStateException("cannot resize states during a check")
    case _ =>
      giveBack(): Unit
      val device = backend.releasable(size.fold(Vector.empty)(s => Vector.fill(CheckStates.Places)(backend.memory(config.recurrent.count(identity), s))))
      val made = host.fold(device)(_.checks(device))
      held = Held.Available(made, size)
      made

  /** Whether there is memory for a check. The memory is asked for once: what was refused, or given
    * back since, is not asked for again.
    */
  def ready(context: Int): Boolean = held match
    case Held.Gone => false
    case _ =>
      try
        take(shape(context)): Unit
        true
      catch case error if MemoryFault.allocationFailed(error) =>
        held = Held.Gone
        false

  /** The marks of a check of `n` proposals behind `known` tokens and the one before them. Without
    * proposals there is nothing to go back from, and nothing is lent.
    */
  def lend(known: Int, n: Int, context: Int): Vector[KeptAfter[backend.Memory]] =
    val rows = Vector(1, 1 + (n + 1) / 2).filter(_ <= n).map(known + _)
    if rows.isEmpty then Vector.empty
    else
      // A second check would write over the states that the first may still go back to.
      held match
        case Held.Lent(_, _) => throw IllegalStateException("a check of proposals begins while the last one is not decided")
        case _ => ()
      val size = shape(context)
      val states = take(size)
      held = Held.Lent(states, size)
      rows.zip(states.value).map(KeptAfter(_, _))

  def decided(): Unit = held match
    case Held.Lent(of, size) => held = Held.Available(of, size)
    case _ => ()

  /** Gives their memory back, except while a check is under way. Returns whether there was any memory. */
  def giveBack(): Boolean = held match
    case Held.Available(of, _) =>
      held = Held.Gone
      of.release()
      true
    case _ => false

private[scallama] object CheckStates:
  /** The states that a check keeps, as many as the kernels write in one pass (`recurrent.cu`, `streams.cu`). */
  val Places = 2

  /** The most rows of a check: so many are multiplied row by row in one reading of the weights
    * (`Kernels.MaxRowsPerPass`).
    */
  val Rows = 8

  def ready(model: Transformer, context: Int = Int.MaxValue): Boolean = model.layerPass.checks.ready(context)
  def giveBack(model: Transformer): Boolean = model.layerPass.checks.giveBack()
