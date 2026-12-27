package scallama.model

import scallama.backend.{KvPages, StateParking}
import scala.util.control.NonFatal

/** Sequences of a model with recurrent state on their way to host memory and back by `via` (docs/design.md, "Parked
  * conversations"): whole pages of their rows, and states at the places such a sequence can go on from.
  */
private[scallama] final class ParkedStates[M <: Transformer & Singleton](val model: M)(val via: StateParking[model.backend.KvCache, model.backend.Memory]):
  import KvPages.BlockSize

  private def rows(session: model.Session) = StateParking.Rows[model.backend.KvCache, model.backend.Memory](session.cache, session.recurrentState.index)

  /** Brings the cache of `session` back to the device where its rows wait beside it. */
  def bringCache(session: model.Session): Unit = rows(session): Unit

  /** Where `session` has a state that is worth host memory: every mark that lies `least` inputs or more behind the one before it that is, and
    * where it stands. A mark nearer than that saves less than reading on from the one before.
    */
  def places(session: model.Session, least: Int): Seq[Int] =
    val marked = session.recurrentState.places.foldLeft(Vector.empty[Int])((kept, at) => if at - kept.lastOption.getOrElse(0) >= least then kept :+ at else kept)
    val here   = session.position
    if here > 0 && !marked.contains(here) && session.recurrentState.at(here, here).isDefined then marked :+ here else marked

  /** The place `session` goes on from where it keeps at most `kept` positions. */
  def goesOnFrom(session: model.Session, kept: Int): Int = if kept >= session.position then session.position else session.recurrentState.markWithin(kept)

  /** Copies page `page` of `session`, positions it has, to `to`. */
  def out(session: model.Session, page: Int, to: via.Page): Unit =
    require(page >= 0 && (page + 1) * BlockSize <= session.position, s"page $page of a sequence of ${session.position} positions")
    via.out(rows(session), page, to)

  /** Copies the state of `session` at one of its `places` to `to`. */
  def out(session: model.Session, position: Int, to: IndexedSeq[via.Page]): Unit =
    val state = session.recurrentState.at(position, session.position).getOrElse(throw IllegalArgumentException(s"no state at $position"))
    via.out(rows(session), state, position, to)

  /** Makes `session`, which holds a beginning of `prompt` and no more, hold it up to `position`: `parked` are the whole pages
    * before that and the pages of the state there. They are asked for once the device has all the memory this takes: getting that can park another sequence,
    * for which pages make room. A place of its own that lies before stays one. Returns
    * where the session stands: where it did, if there is no room or what was parked is gone.
    */
  def back(session: model.Session, prompt: Array[Input], position: Int)(parked: => Option[(IndexedSeq[via.Page], IndexedSeq[via.Page])]): Int =
    val from = session.position
    require(session.commonPrefix(prompt) == from && from < position && position <= prompt.length, "a parked state follows whole pages of the same text")
    if session.room(prompt.length - from) && session.recurrentState.roomForMark() then for (pages, state) <- parked do
      val to = rows(session)
      try
        for page <- from / BlockSize until pages.length do via.in(to, page, pages(page))
        session.recurrentState.bring(position, session.history)(via.in(to, _, position, state))
        via.finish()
      catch case NonFatal(error) =>
        via.abandon(error)
        session.recurrentState.keepMarks(from)
        throw error
      // Text is at its position on every axis (`Place.text`), where a model has several.
      if model.config.ropeAxes.nonEmpty then session.places ++= (from until position).map(Place.text)
      session.history.append(prompt.slice(from, position))
      session.rewindToMark()
    session.position

private[scallama] object ParkedStates:
  /** What sequences of `context` positions of `model` hold, for a backend that parks them. */
  def shape(model: Transformer, context: Int): StateParking.Shape =
    import model.config
    val indexed = config.indexer.filter(_ => model.backend.choosesBlocks && config.indexMemory(context).isDefined)
    StateParking.Shape(config.kvWidths.toIndexedSeq, config.recurrent.count(identity), Indexing.state(config, context).getOrElse(throw IllegalArgumentException("a model without recurrent state")),
      indexed.map(ix => StateParking.Blocks(config.recurrent.count(!_), ix.block, ix.headDim)))

  /** Whether sequences of `context` positions keep a ring in layers that read a window (a looped model's): no page
    * then holds the rows of every layer at its positions, and what such a sequence held is read again.
    */
  def ringed(model: Transformer, context: Int): Boolean =
    model.config.memory.isDefined && model.layout(context.min(model.config.trainedContext)).compact

  /** The bytes of weights that the processor reads from the file while the model serves: the experts that are not on the device, and
    * what is looked up by token.
    */
  def reading(model: Transformer): Long =
    val looked = model.gguf.tensors.values.filter(t => !t.name.startsWith("blk.") && !t.name.startsWith("output")).map(_.data.byteSize()).sum
    looked + model.backend.expertCache.fold(0L)(use => use.totalBytes - use.cachedBytes)
