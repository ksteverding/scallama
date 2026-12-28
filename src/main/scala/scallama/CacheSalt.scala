package scallama

import scallama.model.Transformer

/** Helpers for cache salt and reuse in the scheduler's KV-sharing logic. They are kept out
  * of `Scheduler` so that its file stays under its line limit.
  */
private[scallama] object CacheSalt:
  /** The `cache_salt` of the request behind `command`; commands without a request carry none. */
  def saltOf(command: Command): String = command match
    case Command.Generate(job) => job.request.cacheSalt
    case _                     => ""

  /** Whether `session` can keep serving `salt`: an empty slot or one that already holds `salt`. */
  def usable(session: Transformer#Session, salt: String): Boolean =
    session.position == 0 || session.history.cacheSalt == salt
