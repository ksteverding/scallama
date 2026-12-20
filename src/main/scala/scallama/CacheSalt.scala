package scallama

import scallama.model.Transformer

/** Salt and reuse helpers for the scheduler's KV-sharing logic, kept out of `Scheduler` so the
  * file stays under its line limit.
  */
private[scallama] object CacheSalt:
  /** The `cache_salt` of the request behind `command`; commands without a request carry none. */
  def saltOf(command: Command): String = command match
    case Command.Generate(job) => job.request.cacheSalt
    case _                     => ""

  /** Whether `session` can keep serving `salt`: an empty slot or one that already holds `salt`.
    * Repeated in four places in `Scheduler`; centralized here.
    */
  def usable(session: Transformer#Session, salt: String): Boolean =
    session.position == 0 || session.history.cacheSalt == salt
