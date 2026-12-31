package scallama.model

import scallama.Top
import scallama.sampling.SamplingParams
import scala.util.Using

/** Drafts tokens for sequences of `model`, most from what its last pass left on the device. It is
  * the assistant that a Gemma 4 comes with (`Assisting`), the prediction layer in the
  * file of a dense Qwen (`PredictionLayer`), a `dflash` file (`DFlashDrafter`, `DSparkDrafter`) or a small model
  * (`DraftModel`). `Drafting` decides which sequences it drafts for and how many tokens.
  */
private[scallama] trait Proposer[M <: Transformer & Singleton]:
  import Proposer.Few

  val model: M

  /** Whether its drafts are checked only in a pass that its sequence has alone. The rows of
    * such a pass have the numbers of plain steps, to the bit (`StablePass.Check`).
    */
  def alone: Boolean = false

  /** Whether it can go on behind rows that are no tokens, those of an image or of sound. Such a
    * conversation is not drafted for otherwise.
    */
  def takesMedia: Boolean = false

  /** Whether it computes a block at once, possibly followed by serial selection (`DraftLength`). */
  def whole: Boolean = false

  /** The most tokens it drafts for a sequence before a pass checks them: none while it rests, and none once it gave its memory back. */
  def most: Int = Int.MaxValue

  /** Whether it still has its memory, also while it rests. */
  def present: Boolean = most > 0

  /** The least share of the likeliest token with which a draft goes on, where that is not the
    * one for a model's own decoder (`EngineOptions.assistantMinConfidence`).
    */
  def minConfidence: Option[Double] = None

  /** The bytes that it will take for each sequence of `positions` positions, besides what it
    * took when it was made.
    */
  def cacheBytes(positions: Int): Long = 0L

  /** Gives its device memory back for good, if it can do without it, and says whether there
    * was any. What a check under way needs stays until this is called again.
    */
  def giveBack(): Boolean = false

  /** Where a sequence's draft starts: its sequence, the row of the previous pass whose final
    * state the draft starts from, and the token it reads first.
    */
  final case class Start(session: model.Session, row: Int, token: Int)

  /** Shows the previous pass to a proposer that keeps a history of its own. The rows of
    * `session` begin at row `first` of that pass, and the first `kept` of them stay. `next` is
    * the token after them; there is none behind the last pass of an answer. A proposer that
    * works on one sequence alone is shown only the passes its sequence had alone. What else
    * happened to the sequence since the last call, the sequence's own history tells
    * (`SessionHistory.stayed`).
    */
  def follow(session: model.Session, kept: Int, next: Option[Int], first: Int = 0): Unit = ()

  /** Runs once through what a request alone repeats, on a sequence of at most `context` positions that
    * is then given up. A kernel that is compiled during the first rounds would count towards the time
    * they take (`DraftLength`).
    */
  def rehearse(context: Int): Unit =
    val positions = context.min(2 * (most + 1))
    Using.resource(model.newSession(positions, paged = false, positions, cuts = false, pages = false)) { session =>
      for rows <- most + 1 to 1 by -1 if session.position + rows < positions do
        model.evalTogetherEach(Seq(session -> Input.tokens(new Array[Int](rows))), Sources.none, Seq(rows), Some(Few), () => ()): Unit
        session.truncate(session.position - rows + 1): Unit
        follow(session, 1, Some(0))
        if follows(session) then draftBatch(Seq(Start(session, 0, 0)), most, Some(Few))((_, _) => Some(0))
    }

  /** Whether it can start from where `session` stands. */
  def follows(session: model.Session): Boolean = true

  /** Drafts for several sequences in step. Sequence `i` starts as `starts(i)` says, from the
    * pass before, so nothing may have been evaluated since. Each step calls `propose` for
    * every sequence that still proposes, with the logits that follow its token: the `k`
    * largest, or all of them without `k`. `propose` answers with the token the sequence
    * continues with, or with none to end it. The draft ends after `length` steps or when no
    * sequence continues.
    */
  def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit

private[scallama] object Proposer:
  /** As many of the largest logits as a request usually asks for. */
  private val Few = SamplingParams.DefaultTopK
