package scallama.model

import scallama.Top

/** What drafts tokens for sequences of `model` from what its last pass left on the device: the
  * assistant that a Gemma 4 comes with (`Assisting`) or the prediction layer in the file of a dense Qwen
  * (`PredictionLayer`). `Drafting` decides for whom and how much.
  */
private[scallama] trait Proposer[M <: Transformer & Singleton]:
  val model: M

  /** Whether what it drafts is checked only in a pass that its sequence has alone, whose rows have the
    * numbers of plain steps, to the bit (`StablePass.Check`).
    */
  def alone: Boolean = false

  /** The most tokens it drafts for a sequence before a pass checks them, none once it gave its memory back. */
  def most: Int = Int.MaxValue

  /** Gives its device memory back for good, where it does without; whether there was any. What a check that is
    * under way needs stays until this is asked again.
    */
  def giveBack(): Boolean = false

  /** Where a lane of a burst starts: its sequence, the row of the pass before whose final
    * state it starts from, and the token it reads first.
    */
  final case class Start(session: model.Session, row: Int, token: Int)

  /** Shows a proposer that keeps a history of its own the pass before, which read `session` alone and of
    * whose rows the first `kept` stay. `next` is the token after them.
    */
  def follow(session: model.Session, kept: Int, next: Int): Unit = ()

  /** `session` goes on with rows that no pass read (`Fork`): a history of what it held before says nothing of them. */
  def beginsAnew(session: Transformer#Session): Unit = ()

  /** Whether it can start from where `session` stands. */
  def follows(session: model.Session): Boolean = true

  /** Drafts for several sequences in step. Lane `i` starts as `starts(i)` says, from the pass
    * before, so nothing may have been evaluated since. Every step gives each lane that still
    * proposes what follows its token, the `k` largest logits or without `k` all of them, and
    * `propose` answers with the token the lane goes on with, or with none to end it. The
    * burst ends after `length` steps or when no lane goes on.
    */
  def burst(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit
