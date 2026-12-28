package scallama

import scallama.model.{Fork, Input, SessionRoom, Transformer}
import scala.collection.mutable

/** Lets a prompt of a model with recurrent state begin with a copy of what another slot has
  * read. The copy ends at the last mark that slot made within the prefix its history shares
  * with the prompt (`model.Fork`). A slot gives only to a request with the same salt as its
  * history. The source slot may be in use, because what it has read up to a mark is never
  * written again.
  *
  * When requests come together, the first reads the part they have in common, and the others
  * wait for its mark (`ready`). Where no mark lies near the point where two prompts part, one
  * is made there. The reader makes it for the requests that wait. A prompt that finds text in
  * common with a slot but no mark near the point where they part makes one for the next such
  * prompt.
  *
  * @param idle       the slots nobody uses; a memory shortage takes memory from one of them
  * @param beginsAnew told about a slot that loses what it held because it receives a copy
  */
private final class PrefixForks[M <: Transformer & Singleton](val model: M)(idle: mutable.Buffer[model.Session], beginsAnew: Transformer#Session => Unit) extends Prefixes[M]:
  import Job.LeastGain

  def borrow(target: model.Session, prompt: Array[Input], kept: Int, slots: Iterable[model.Session]): Int =
    best(target, prompt, slots).filter(_(1) > kept).fold(kept)((source, tokens) => fork(source, target, prompt, tokens, kept))

  override def offers(target: model.Session, prompt: Array[Input], slots: Iterable[model.Session]): Int = best(target, prompt, slots).fold(0)(_(1))

  private def best(target: model.Session, prompt: Array[Input], slots: Iterable[model.Session]): Option[(model.Session, Int)] =
    givers(target, slots).map(s => s -> Fork.gives(s, prompt, target.history.sourceKeys)).maxByOption(_(1))

  private def givers(target: model.Session, slots: Iterable[model.Session]) =
    slots.iterator.filter(s => (s ne target) && s.position > 0 && s.history.cacheSalt == target.history.cacheSalt)

  /** A refused fork keeps the prefix that `target` held before. Once copying starts, the old rows
    * of `target` may have been overwritten.
    */
  private def fork(source: model.Session, target: model.Session, prompt: Array[Input], tokens: Int, kept: Int): Int =
    // An idle source is kept out of `idle` during the copy. A memory shortage must not take its
    // memory while its rows are copied, nor while they come back from host memory for the copy.
    val at = idle.indexOf(source)
    if at >= 0 then idle.remove(at): Unit
    try
      def ready = Fork.keeps(source, tokens) && (kept == 0 || target.room(prompt.length - target.position))
      if !unlessShort(ready)(_ => false) then kept
      else
        beginsAnew(target)
        unlessShort(Fork(model)(source, target, prompt, tokens, reserved = kept > 0))(emptied(target, _))
    finally if at >= 0 then idle.insert(at.min(idle.length), source)

  private def unlessShort[A](work: => A)(otherwise: Throwable => A): A =
    try work
    catch case error if SessionRoom.refused(error) => otherwise(error)

  /** Where there is not even memory for an empty slot, the request ends there, as it would
    * without a copy.
    */
  private def emptied(target: model.Session, error: Throwable): Int =
    try target.truncate(0)
    catch case _: IllegalStateException => throw error

  override def begins(job: Job, slot: model.Session, slots: Iterable[model.Session]): Unit =
    val parts = givers(slot, slots).map(_.history.boundPrefix(job.prompt.inputs, slot.history.sourceKeys)).maxOption.getOrElse(0)
    if parts - job.restWithin(parts).fold(slot.position)(_.max(slot.position)) >= LeastGain then job.addRest(parts)

  /** What a request waits for: that `leader` reads up to `stop`, where it leaves a mark. */
  private final case class Wait(leader: Job, stop: Int)
  // The requests that were looked at, with what each waits for, if anything. Only an earlier
  // request is waited for, and no new earlier request can appear later. So a request is looked
  // at again only when its wait is over.
  private val waits = mutable.WeakHashMap.empty[Job, Option[Wait]]

  def ready(job: Job, slot: model.Session, earlier: Iterator[Job], slots: Iterable[model.Session]): Boolean =
    if job.completionTokens > 0 || job.pendingCount <= 1 then true
    else
      val readers = earlier.filter(leader => leader.completionTokens == 0 && leader.request.cacheSalt == job.request.cacheSalt).toVector
      waits.get(job) match
        case Some(None) => true
        case Some(Some(Wait(leader, stop))) if leader.read < stop && readers.exists(_ eq leader) => false
        case before =>
          // The mark is there, or the reader has gone and what it read remains in the slot.
          if before.isDefined then
            val held = slot.position
            val kept = borrow(slot, job.prompt.inputs, held, slots)
            if kept != held then
              job.resumePrompt(kept)
              job.cached += kept - held
          val next = readers.flatMap(waitFor(job, _)).maxByOption(_.stop).filter(_.stop - slot.position >= LeastGain)
          waits(job) = next
          next.isEmpty

  /** The last mark that `leader` will leave within the part its prompt shares with the prompt of `job`. */
  private def waitFor(job: Job, leader: Job): Option[Wait] =
    val parts = job.prompt.commonPrefix(leader.prompt).min(job.prompt.inputs.length - 1)
    if parts - job.read >= LeastGain && leader.restWithin(parts).forall(parts - _ >= LeastGain) then leader.addRest(parts)
    leader.restWithin(parts).filter(_ > leader.read).map(Wait(leader, _))

  /** What was read of the prompt is marked for the next prompt that begins the same way. This
    * happens before the slot goes back to its last mark.
    */
  override def leaves(job: Job, slot: model.Session): Unit =
    if job.completionTokens == 0 && job.pendingCount > 0 && Fork.unmarked(slot) >= LeastGain then slot.mark()

private object PrefixForks:
  /** Whether the slots of an engine with `options` give each other what they have read. */
  def chosen(model: Transformer, options: EngineOptions): Boolean =
    options.parallel > 1 && !options.prefixSharing.contains(false) && Fork.possible(model)
