package scallama.model

import scallama.backend.{Backend, KeptAfter, KvLost, MemorySize, Releasable, Stowed}
import scala.collection.mutable

private[model] final case class ConvTail(end: Int, values: Array[Float])
private[model] final class ConvTails:
  val bySlot = mutable.Map.empty[Int, ConvTail]

/** What the layers remember at a place of a text, kept to go back to. It is not written any more, and every
  * sequence that can go back to it holds it.
  */
private[model] final class Kept[S](val state: S):
  private val holders = java.util.concurrent.atomic.AtomicInteger(1)
  def held(): Kept[S] = { holders.incrementAndGet(); this }
  /** One holder less; the state, where that was the last one. */
  def letGo(): Option[S] = Option.when(holders.decrementAndGet() == 0)(state)

private[model] final class LayerMemory[B <: Backend & Singleton](val backend: B, config: ModelConfig, context: Int = 0, first: Int = 0) extends SessionCache.Beside:
  /** The indexer's keys of a sequence that may outgrow what attention reads whole (`Indexing`),
    * with room for as many positions as the cache has, which grows and leaves the device with it.
    */
  private enum Index:
    case Here(positions: Int, memory: backend.Memory)
    case Away(host: Option[Stowed[MemorySize, backend.Memory]])
  private def sized(positions: Int) = config.indexMemory(context, positions)
  private val indexed = new java.util.concurrent.atomic.AtomicReference(
    sized(first).filter(_ => backend.choosesBlocks).map(size => Index.Here(first, backend.memory(config.recurrent.count(!_), size)): Index))
  def index: Option[backend.Memory] = indexed.get().collect { case Index.Here(_, memory) => memory }

  /** Where there is no memory for a larger index it stays as it is. */
  def room(positions: Int): Boolean =
    def larger(make: MemorySize => backend.Memory): Option[backend.Memory] =
      try sized(positions).map(size => backend.allocatingState(make(size)))
      catch case error if VerificationShortage.allocationFailed(error) => None
    indexed.get().forall {
      case Index.Here(held, _) if held >= positions => true
      case Index.Here(_, memory) =>
        larger(backend.memory(config.recurrent.count(!_), _)).exists { more =>
          backend.remember(memory, more)
          indexed.set(Some(Index.Here(positions, more)))
          backend.releaseMemory(memory)
          true
        }
      case Index.Away(host) => larger(size => host.fold(backend.memory(config.recurrent.count(!_), size))(_.back(size))).exists { memory => indexed.set(Some(Index.Here(positions, memory))); true }
    }

  def stow(rows: Int): Unit = if rows == 0 then
    val unused = spare.toVector
    spare.clear()
    unused.foreach(backend.releaseMemory)
    indexed.set(leftIndex().map(_ => Index.Away(None)))
  else
    try for case Index.Here(_, memory) <- indexed.get(); part <- sized(rows); host <- backend.stowMemory(memory, part) do indexed.set(Some(Index.Away(Some(host))))
    catch case lost: KvLost =>
      indexed.set(Some(Index.Away(None)))
      throw lost

  def stowedBytes: Long = indexed.get().collect { case Index.Away(Some(host)) => host.bytes }.getOrElse(0L)

  /** Gives back what the index holds, here or on the host. */
  private def leftIndex(): Option[Unit] = indexed.getAndSet(None).map {
    case Index.Here(_, memory) => backend.releaseMemory(memory)
    case Index.Away(host) => host.foreach(_.close())
  }

  private def fresh(size: scallama.backend.MemorySize) = backend.memory(config.recurrent.count(identity), size)
  private val owned = new java.util.concurrent.atomic.AtomicReference(config.memory.map(fresh))
  def live: Option[backend.Memory] = owned.get()
  // A rewind or a failed pass can leave the live memory ahead of the last mark.
  private var ahead = false
  val tails = config.conv.map(_ => ConvTails())
  private final case class Mark(at: Int, kept: Kept[backend.Memory], tails: Map[Int, ConvTail])
  private val marks = mutable.ArrayBuffer.empty[Mark]
  /** The memory of a mark that went, for the next one: one at the most. */
  private val spare = mutable.ArrayBuffer.empty[backend.Memory]
  /** The places of a check whose proposals are being decided. They come after every mark. */
  private val checked = mutable.ArrayBuffer.empty[Mark]

  private def last: Option[Mark] = checked.lastOption.orElse(marks.lastOption)
  def lastMark: Int = last.fold(0)(_.at)
  /** The last place marked within the first `end` positions. */
  def markWithin(end: Int): Int = marks.reverseIterator.map(_.at).find(_ <= end).getOrElse(0)

  /** Gives `gone` up: what no other sequence holds is this one's spare, or goes back to the backend. */
  private def letGo(gone: Iterable[Mark]): Unit =
    val free = gone.flatMap(_.kept.letGo()).toVector
    val kept = free.take(1 - spare.length)
    spare ++= kept
    scallama.backend.Closing.inOrder(free.drop(kept.length).map(state => () => backend.releaseMemory(state))*)

  /** Goes on from the places `other` has marked within the first `end` positions, which both hold from then on.
    * Nothing is copied: what this sequence remembers itself comes from the last of them (`restore`).
    */
  def adopt(other: LayerMemory[backend.type], end: Int): Unit =
    require(marks.isEmpty, "a sequence takes over the places of another before it has its own")
    marks ++= other.marks.iterator.takeWhile(_.at <= end).map(mark => Mark(mark.at, mark.kept.held(), mark.tails))

  def keepMarks(keep: Int): Unit =
    checked.takeInPlace(checked.count(_.at <= keep)): Unit
    val (retained, gone) = marks.toSeq.partition(_.at <= keep)
    marks.takeInPlace(retained.size)
    letGo(gone)

  /** Goes back to the last mark: what the sequence remembers is that again before it reads on (`restore`). The mark's position. */
  def windBack(): Int =
    ahead = true
    lastMark

  def restore(): Unit = if ahead then
    for state <- live do last.fold(backend.clear(state))(m => backend.remember(m.kept.state, state))
    tails.foreach { t =>
      t.bySlot.clear()
      last.foreach(m => t.bySlot ++= m.tails)
    }
    ahead = false

  def mark(position: Int, history: SessionHistory): Unit = for state <- live if !marks.lastOption.exists(_.at == position) do
    restore()
    keep(position, history, tails.fold(Map.empty[Int, ConvTail])(_.bySlot.toMap))(backend.remember(state, _))

  /** Marks `position`, behind every other mark, with a state that `write` makes: one that comes from somewhere else than the sequence. */
  def bring(position: Int, history: SessionHistory)(write: backend.Memory => Unit): Unit =
    require(position > lastMark, s"a state at $position behind the mark at $lastMark")
    keep(position, history, Map.empty)(write)

  /** Marks `position`, which a pass has read past: it left the state there in `spareState`. */
  def marked(position: Int, history: SessionHistory): Unit = bring(position, history)(_ => ())

  private def keep(position: Int, history: SessionHistory, tails: Map[Int, ConvTail])(write: backend.Memory => Unit): Unit = for size <- config.memory do
    if marks.length == Transformer.MaxMarks then
      // The ends of old turns go. The first places are what other conversations share.
      val dropped = marks.remove(marks.length - 2)
      history.forgetMark(dropped.at)
      letGo(Some(dropped))
    val made = backend.allocatingState {
      val to = spare.lastOption.getOrElse(fresh(size))
      write(to)
      to
    }
    spare.clear()
    marks += Mark(position, Kept(made), tails)

  /** What is remembered at `position`, where that is marked or `end`, where the sequence stands. Behind proposals that
    * are not decided it does not stand yet, and the places of their check are nobody else's.
    */
  def at(position: Int, end: Int): Option[backend.Memory] =
    marks.find(_.at == position).map(_.kept.state).orElse(live.filter(_ => position == end && !ahead && !undecided))
  /** The marked positions, in their order. */
  def places: Seq[Int] = marks.iterator.map(_.at).toSeq

  /** A pass from `start` that checked proposals can lose any of them. It left the state after some of
    * its rows in `lent`: places to go back to, beside the marks, until the proposals are decided
    * (`settle`). They are published here once the pass has written the state of every layer.
    */
  def checkedFrom(start: Int, lent: Vector[KeptAfter[backend.Memory]]): Unit =
    checked ++= lent.map(kept => Mark(start + kept.rows, Kept(kept.state), Map.empty)): Unit

  def undecided: Boolean = checked.nonEmpty
  def settle(): Unit = checked.clear()

  /** A state for the check of one proposal, which the sequence keeps for the next check. */
  def spareState: backend.Memory =
    if spare.isEmpty then
      try spare += backend.allocatingState(fresh(config.memory.get))
      catch case error if VerificationShortage.allocationFailed(error) => throw VerificationShortage(error)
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
    tails.foreach(_.bySlot.clear())
    scallama.backend.Closing.inOrder(states.map(state => () => backend.releaseMemory(state)) :+ (() => leftIndex(): Unit)*)

/** Where a check of proposals leaves what the layers remember after some of its rows. One sequence at a time has
  * proposals checked, and they are decided before the next pass, so all sequences share these.
  *
  * A state of Qwen4 is 66 MB, so a check of any length has two: after the token before the first proposal, where the
  * sequence goes on if that one is wrong, and half-way through the proposals. Tokens that were right beyond such a
  * place are read again with the next pass (`Steps.checked`). With recorded answers and bursts of up to seven this
  * lost less than 1% to a state for every row.
  */
private[model] final class CheckStates[B <: Backend & Singleton](val backend: B, config: ModelConfig):
  private enum Held:
    /** Nothing yet: the memory is taken when it is first wanted. */
    case Untaken
    /** @param lent from the pass of a check until its proposals are decided */
    case States(of: Releasable[Vector[backend.Memory]], lent: Boolean)
    /** Given back or refused. */
    case Gone
  private var held: Held = Held.Untaken

  /** Takes their memory now, so that no check has to find it. */
  def prepare(): Vector[backend.Memory] = take().value

  private def take(): Releasable[Vector[backend.Memory]] = held match
    case Held.States(of, _) => of
    case _ =>
      val made = backend.releasable(config.memory.fold(Vector.empty)(size => Vector.fill(CheckStates.Places)(backend.memory(config.recurrent.count(identity), size))))
      held = Held.States(made, lent = false)
      made

  /** Whether there is memory for a check. It is asked for once: what was refused, or given back since, is not asked for again. */
  def ready(): Boolean = held match
    case Held.States(_, _) => true
    case Held.Gone => false
    case Held.Untaken =>
      try
        take(): Unit
        true
      catch case error if VerificationShortage.allocationFailed(error) =>
        held = Held.Gone
        false

  /** The places of a check of `n` proposals behind `known` tokens and the one before them. Without proposals there is
    * nothing to go back from, and nothing is lent.
    */
  def lend(known: Int, n: Int): Vector[KeptAfter[backend.Memory]] =
    val rows = Vector(1, 1 + (n + 1) / 2).filter(_ <= n).map(known + _)
    if rows.isEmpty then Vector.empty
    else
      val states = take()
      held = Held.States(states, lent = true)
      rows.zip(states.value).map(KeptAfter(_, _))

  def decided(): Unit = held match
    case Held.States(of, true) => held = Held.States(of, lent = false)
    case _ => ()

  /** Gives their memory back, but for a check that is under way; whether there was any. */
  def giveBack(): Boolean = held match
    case Held.States(of, false) =>
      held = Held.Gone
      of.release()
      true
    case _ => false

private[scallama] object CheckStates:
  /** The states that a check keeps, as many as the kernels write in one pass (`recurrent.cu`, `streams.cu`). */
  val Places = 2

  /** The most rows of a check: so many are multiplied row by row in one reading of the weights (`Kernels.MaxRowsPerPass`). */
  val Rows = 8

  def ready(model: Transformer): Boolean = model.walk.checks.ready()
  def giveBack(model: Transformer): Boolean = model.walk.checks.giveBack()
