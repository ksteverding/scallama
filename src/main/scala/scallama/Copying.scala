package scallama

import scallama.model.{CheckStates, Transformer}
import scala.collection.mutable

/** Copies for a request that a prediction layer drafts for: what followed the same words earlier in
  * its own text (`PromptLookup`). The layer proposes two tokens at most. Where an answer writes a
  * file out again, a copy brings seven, so without copies the layer made such answers slower:
  * Nemotron 3.5 Lightning edited a file at 184 tokens/s with its layer alone and at 253 with
  * copies alone (Quadro RTX 8000).
  *
  * In each round one of the two proposes, whichever promises more tokens a second. The rounds with
  * a copy are timed here by their length, those of the layer in `DraftLength`. The model draws
  * after each copied token as in plain steps, and the token is kept if it is the one drawn.
  *
  * The scheduler's thread owns this. The layer drafts for one request at a time, so there is one text.
  */
private final class Copying:
  import Copying.*

  private var now = Now()
  private val gates = Vector.fill(PromptLookup.Trusts)(LookupGate())
  /** The time of a round by the number of copied tokens. */
  private val timings = mutable.Map.empty[Int, DraftLength.Timing].withDefaultValue(DraftLength.Timing())

  def forget(job: Job): Unit = now = Now(now.text.filterNot(_.job eq job))

  /** The end of the last round, if that had a copy. A round is not `whole` if its pass read other rows too. */
  def finish(end: Long, whole: Boolean): Unit =
    for (length, start) <- now.awaited if whole do timings(length) = timings(length).observe(end - start)
    now = now.copy(awaited = None)

  /** A copy of at most `room` tokens for the round that began at `start`, if it promises more
    * than `rival`, the tokens a nanosecond of the layer's best round. That is None until one is timed.
    */
  def choose(job: Job, session: Transformer#Session, room: Int, start: Long, rival: Option[Double]): Option[Copy] =
    val text  = now.text.filter(_.job eq job).getOrElse(Text(job, PromptLookup.Index(Array.emptyIntArray)))
    val fresh = (text.index.length until session.position).iterator.map(session.history.apply) ++ job.pending
    text.index.add(fresh.map(_.number))
    val copy = text.index.draft(room.min(MostCopied)).filter(found => found.tokens.nonEmpty && promises(found, text.checks, rival))
    now = now.copy(text = Some(text), awaited = copy.map(_.tokens.length -> start))
    copy.map(found => Copy(found.tokens.toVector, found.trust))

  private def promises(found: PromptLookup.Proposal, checks: Int, rival: Option[Double]): Boolean =
    val gate = gates(found.trust)
    val long = found.trust == PromptLookup.Trusts - 1
    val rate = timings(found.tokens.length).measured.map((1 + gate.expected(found.tokens.length)) / _)
    if long && checks < Trial then true
    else if gate.keepsLittle then false
    else rate.zip(rival).fold(long)(_ > _)

  /** A check is about to be settled: of `copy`, of which the model kept `kept` tokens, or of the layer's proposals. */
  def checked(copy: Option[Copy], kept: Int): Unit =
    for own <- copy do gates(own.trust).note(own.tokens.length, kept)
    now = now.copy(text = now.text.map(text => text.copy(checks = text.checks + copy.size)), ofCopy = copy.isDefined)

  /** Whether the check that is being settled was of a copy. It says nothing about the layer. */
  def settles: Boolean = now.ofCopy

private object Copying:
  /** Tokens copied from the text of a request, and how far such copies are trusted (`PromptLookup.Proposal`). */
  final case class Copy(tokens: Vector[Int], trust: Int)

  /** The text of the request that is drafted for, and how many copies from it were checked. */
  private final case class Text(job: Job, index: PromptLookup.Index, checks: Int = 0)

  /** @param awaited the copied tokens of the round under way, and when it began */
  private final case class Now(text: Option[Text] = None, awaited: Option[(Int, Long)] = None, ofCopy: Boolean = false)

  /** A check of a model that remembers reads the pending token and these. */
  val MostCopied = CheckStates.Rows - 1

  /** The first checks of long matches in each request. What the texts before it were like does not
    * rule them out.
    */
  private val Trial = 4
