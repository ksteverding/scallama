package scallama

import scallama.model.{Input, Transformer}

/** What a sequence that goes on beyond what is held of it (`model.SessionCache`) is told
  * when a prompt begins on it.
  */
private object GoingOn:
  /** Says what stays when the sequence outgrows its cache, which is what it begins with: its
    * task. And a prompt that begins anew and is longer than what is held is read at its
    * beginning and at its end, the middle left unread: reading it would cost its length, and
    * leave no more of it in the cache.
    *
    * @param kept  the positions of the prompt the session holds already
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
