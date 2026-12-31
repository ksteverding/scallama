package scallama

import scallama.model.{Input, Transformer}

/** What a sequence is told when a prompt begins on it, where the sequence continues beyond
  * what is held of it (`model.SessionCache`).
  */
private object PromptStart:
  /** Says what stays when the sequence outgrows its cache: what it begins with, its task.
    * A prompt that begins anew and is longer than what is held is read at its beginning and
    * at its end, with the middle left unread. Reading the middle would cost its length, and
    * would leave no more of the prompt in the cache.
    *
    * @param kept  the positions of the prompt that the session already holds
    * @param plain whether the prompt is text alone
    * @return from where the prompt is to be read on
    */
  def begin(session: Transformer#Session, prompt: Array[Input], kept: Int, plain: Boolean): Int =
    if kept == 0 then session.keep(prompt.length)
    session.plan(prompt.length).filter(_ => kept == 0 && plain).fold(kept) { ends =>
      if ends.lead > 0 then session.eval(prompt.take(ends.lead)): Unit
      session.skip(prompt.slice(ends.lead, ends.resume))
      ends.resume
    }
