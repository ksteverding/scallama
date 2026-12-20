package scallama.model

import scallama.backend.Backend
import scala.collection.mutable

private[model] final case class ConvTail(end: Int, values: Array[Float])
private[model] final class ConvTails:
  val bySlot = mutable.Map.empty[Int, ConvTail]

private[model] final class LayerMemory[B <: Backend & Singleton](val backend: B, config: ModelConfig, context: Int = 0):
  /** The indexer's keys of a sequence that may outgrow what attention reads whole (`Indexing`). */
  val index: Option[backend.Memory] = config.indexMemory(context).filter(_ => backend.choosesBlocks).map(backend.memory(config.recurrent.count(!_), _))
  private def fresh(size: scallama.backend.MemorySize) = backend.memory(config.recurrent.count(identity), size)
  private val owned = new java.util.concurrent.atomic.AtomicReference(config.memory.map(fresh))
  def live: Option[backend.Memory] = owned.get()
  val tails = config.conv.map(_ => ConvTails())
  private final case class Mark(at: Int, state: backend.Memory, tails: Map[Int, ConvTail])
  private val marks = mutable.ArrayBuffer.empty[Mark]
  private val spare = mutable.ArrayBuffer.empty[backend.Memory]

  def lastMark: Int = marks.lastOption.fold(0)(_.at)

  def keepMarks(keep: Int): Unit =
    val (retained, gone) = marks.toSeq.partition(_.at <= keep)
    spare ++= gone.map(_.state)
    marks.takeInPlace(retained.size): Unit

  def restore(): Unit =
    for state <- live do marks.lastOption.fold(backend.clear(state))(m => backend.remember(m.state, state))
    tails.foreach { t =>
      t.bySlot.clear()
      marks.lastOption.foreach(m => t.bySlot ++= m.tails)
    }

  def mark(position: Int, history: SessionHistory)(restore: => Unit): Unit =
    for state <- live if !marks.lastOption.exists(_.at == position); size <- config.memory do
      restore
      if marks.length == Transformer.MaxMarks then
        val dropped = marks.remove(1)
        history.forgetMark(dropped.at)
        spare += dropped.state
      val copy = backend.allocatingState {
        val to = spare.lastOption.getOrElse(fresh(size))
        backend.remember(state, to)
        to
      }
      spare.dropRightInPlace(1)
      marks += Mark(position, copy, tails.fold(Map.empty[Int, ConvTail])(_.bySlot.toMap))

  /** A verification has one temporary rewind point. Lend it a spare state
    * without evicting a prompt checkpoint. Publish it only once the backend
    * has written the state of every layer. `decide` restores it before returning
    * if the second input was rejected.
    */
  def checking[A, B](at: Int)(write: backend.Memory => A)(decide: A => B): B =
    require(config.conv.isEmpty && config.delta.nonEmpty && config.streams.nonEmpty,
      "a temporary checkpoint needs a stream model with linear attention")
    val ops = backend.streamOps.getOrElse(throw UnsupportedOperationException(s"${backend.name} cannot check a pair of tokens"))
    if spare.isEmpty then
      try spare += backend.allocatingState(fresh(config.memory.get))
      catch case error if VerificationShortage.allocationFailed(error) => throw VerificationShortage(error)
    val state = spare.last
    val rows = write(ops.checking(live.get, state))
    val middle = Mark(at, state, Map.empty)
    spare.dropRightInPlace(1)
    marks += middle
    try decide(rows)
    finally if marks.lastOption.exists(_ eq middle) then
      marks.dropRightInPlace(1)
      spare += state

  def release(): Unit =
    val states = (owned.getAndSet(None).iterator ++ marks.iterator.map(_.state) ++ spare.iterator ++ index.iterator).toVector
    marks.clear()
    spare.clear()
    tails.foreach(_.bySlot.clear())
    scallama.backend.Closing.inOrder(states.map(state => () => backend.releaseMemory(state))*)
