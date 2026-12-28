package scallama.model

import scallama.Top

/** Drafts tokens for sequences of `model` from what its last pass left on the device. It is
  * the assistant that a Gemma 4 comes with (`Assisting`) or the prediction layer in the
  * file of a dense Qwen (`PredictionLayer`). `Drafting` decides which sequences it drafts
  * for and how many tokens.
  */
private[scallama] trait Proposer[M <: Transformer & Singleton]:
  val model: M

  /** Whether its drafts are checked only in a pass that its sequence has alone. The rows of
    * such a pass have the numbers of plain steps, to the bit (`StablePass.Check`).
    */
  def alone: Boolean = false

  /** The most tokens it drafts for a sequence before a pass checks them, none once it gave its memory back. */
  def most: Int = Int.MaxValue

  /** Gives its device memory back for good, if it can do without it, and says whether there
    * was any. What a check under way needs stays until this is called again.
    */
  def giveBack(): Boolean = false

  /** Where a sequence's draft starts: its sequence, the row of the previous pass whose final
    * state the draft starts from, and the token it reads first.
    */
  final case class Start(session: model.Session, row: Int, token: Int)

  /** Shows the previous pass to a proposer that keeps a history of its own. That pass read
    * `session` alone, and the first `kept` of its rows stay. `next` is the token after them.
    */
  def follow(session: model.Session, kept: Int, next: Int): Unit = ()

  /** `session` continues with rows that no pass read (`Fork`): a history of what it held
    * before says nothing about them.
    */
  def beginsAnew(session: Transformer#Session): Unit = ()

  /** Whether it can start from where `session` stands. */
  def follows(session: model.Session): Boolean = true

  /** Drafts for several sequences in step. Sequence `i` starts as `starts(i)` says, from the
    * pass before, so nothing may have been evaluated since. Each step calls `propose` for
    * every sequence that still proposes, with the logits that follow its token: the `k`
    * largest, or all of them without `k`. `propose` answers with the token the sequence
    * continues with, or with none to end it. The draft ends after `length` steps or when no
    * sequence continues.
    */
  def burst(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit
