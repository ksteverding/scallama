package scallama

import scallama.model.{ContextOverflow, Fork, Input, Transformer, VerificationShortage}
import scala.collection.mutable

/** Lets a prompt of a model with recurrent state begin with a copy of what another slot has read, from the last
  * place that one has marked in what the two have in common (`model.Fork`). A slot gives only to the salt of the
  * request its history belongs to. It may be in use: what it has read up to a mark is not written again.
  *
  * Of requests that come together the first reads what they have in common, and the others wait for its mark
  * (`ready`). Where no mark would lie near the place where two prompts part, one is made there: by the reader for
  * those that wait, and by a prompt that finds the text it has in common with a slot without one, for the next such prompt.
  *
  * @param idle       the slots nobody uses, out of which a shortage takes memory
  * @param beginsAnew told of a slot that loses what it held for a copy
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

  /** A refused fork keeps the target's prefix. Once copying starts its old rows may have been overwritten. */
  private def fork(source: model.Session, target: model.Session, prompt: Array[Input], tokens: Int, kept: Int): Int =
    // An idle slot is not given back for the memory of its own copy, nor while its rows come back from host memory for it.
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
    catch
      case error if VerificationShortage.allocationFailed(error) => otherwise(error)
      // A slot whose rows wait in host memory finds no room to come back.
      case error: ContextOverflow => otherwise(error)

  /** Where there is not even the memory of an empty slot, that is what ends the request, as it does without a copy. */
  private def emptied(target: model.Session, error: Throwable): Int =
    try target.truncate(0)
    catch case _: IllegalStateException => throw error

  override def begins(job: Job, slot: model.Session, slots: Iterable[model.Session]): Unit =
    val parts = givers(slot, slots).map(_.history.boundPrefix(job.prompt.inputs, slot.history.sourceKeys)).maxOption.getOrElse(0)
    if parts - job.restWithin(parts).fold(slot.position)(_.max(slot.position)) >= LeastGain then job.addRest(parts)

  /** What a request waits for: that `leader` reads up to `stop`, where it leaves a mark. */
  private final case class Wait(leader: Job, stop: Int)
  // The requests that were looked at, with what each waits for, if anything. Only an earlier request is waited for, and no
  // earlier one comes later, so a request is looked at again only when its wait is over.
  private val waits = mutable.WeakHashMap.empty[Job, Option[Wait]]

  def ready(job: Job, slot: model.Session, earlier: Iterator[Job], slots: Iterable[model.Session]): Boolean =
    if job.completionTokens > 0 || job.pendingCount <= 1 then true
    else
      val readers = earlier.filter(leader => leader.completionTokens == 0 && leader.request.cacheSalt == job.request.cacheSalt).toVector
      waits.get(job) match
        case Some(None) => true
        case Some(Some(Wait(leader, stop))) if leader.read < stop && readers.exists(_ eq leader) => false
        case before =>
          // The mark is there, or its reader has gone and left what it read.
          if before.isDefined then
            val held = slot.position
            val kept = borrow(slot, job.prompt.inputs, held, slots)
            if kept != held then
              job.resumePrompt(kept)
              job.cached += kept - held
          val next = readers.flatMap(waitFor(job, _)).maxByOption(_.stop).filter(_.stop - slot.position >= LeastGain)
          waits(job) = next
          next.isEmpty

  /** The last mark `leader` will leave in what its prompt has in common with that of `job`. */
  private def waitFor(job: Job, leader: Job): Option[Wait] =
    val parts = job.prompt.commonPrefix(leader.prompt).min(job.prompt.inputs.length - 1)
    if parts - job.read >= LeastGain && leader.restWithin(parts).forall(parts - _ >= LeastGain) then leader.addRest(parts)
    leader.restWithin(parts).filter(_ > leader.read).map(Wait(leader, _))

  /** What was read of the prompt is marked for the next that begins so, before the slot goes back to its last mark. */
  override def leaves(job: Job, slot: model.Session): Unit =
    if job.completionTokens == 0 && job.pendingCount > 0 && Fork.unmarked(slot) >= LeastGain then slot.mark()

private object PrefixForks:
  /** Whether the slots of an engine of `options` give each other what they have read. */
  def chosen(model: Transformer, options: EngineOptions): Boolean =
    options.parallel > 1 && !options.prefixSharing.contains(false) && Fork.possible(model)
