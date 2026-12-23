package scallama

import scallama.model.Transformer
import scala.collection.mutable

/** Which slot a request takes. The scheduler's thread owns it, and `idle`: the slots nobody uses,
  * the one that has been idle longest first.
  *
  * @param saved whether a slot holds the final scores of a command's prompt
  * @param forks whether a prompt gets what it has in common with another slot's text wherever it is read (`PrefixForks`)
  */
private final class SlotChoice[M <: Transformer & Singleton](val model: M)(idle: mutable.Buffer[model.Session], saved: (Command, model.Session) => Boolean, forks: Boolean):
  /** Where the last turn ends of the prompt a slot read last, where that has turns. */
  private val turns = mutable.WeakHashMap.empty[model.Session, Int]

  /** `session` begins the prompt of `command`. */
  def begins(command: Command, session: model.Session): Unit =
    turns.updateWith(session)(_ => command.generating.flatMap(_.turnsEnd)): Unit

  /** Whether the conversation in `session` goes on there where its first `kept` positions stay: they hold every turn of the
    * prompt it read last. What came behind those was an answer, which the next prompt has in other words or leaves out.
    */
  def goesOn(session: model.Session, kept: Int): Boolean = turns.get(session).exists(kept >= _)

  /** Takes a slot for `command` out of `idle`, or `another` that is made for it; none where there is
    * neither, or why there is none.
    *
    * An idle session with usable final scores takes precedence. A slot the prompt continues or largely
    * repeats (they share at least half of the shorter) is next, so conversations find
    * their cache. Other prompts get an unused session, a new one while slots remain, or else
    * replace the idle session that shares most with them, the least recently used among equals.
    * A slot only shares with the salt of the request its history belongs to: another client's
    * salt looks like an empty prefix, and an empty cache has no salt of its own.
    *
    * With `forks` a slot is no better for a long beginning that many prompts share: only a prompt that
    * goes on behind the last turn of a slot's prompt continues it, and what is replaced at last is
    * the session that has been idle longest.
    */
  def take(command: Command)(another: => Either[Rejection, Option[model.Session]]): Either[Rejection, Option[model.Session]] =
    val prompt = command.inputs
    val salt   = CacheSalt.saltOf(command)
    def common(s: model.Session) = if CacheSalt.usable(s, salt) then s.history.boundPrefix(prompt, command.sourceKeys) else 0
    def repeats(s: model.Session) = s.position > 0 && s.history.cacheSalt == salt && common(s) * 2 >= Math.min(s.position, prompt.length)
    def best = idle.maxByOption(common) // anew each time
    def continued = if !forks then best.filter(repeats) else idle.filter(s => turns.get(s).fold(repeats(s))(common(s) >= _)).maxByOption(common)
    val chosen = idle.find(s => CacheSalt.usable(s, salt) && saved(command, s)).orElse(continued).orElse(idle.find(_.position == 0))
    val slot = chosen.fold(another)(s => Right(Some(s))) match
      case made @ Right(Some(_)) => made
      case refused               => (if forks then idle.headOption else best).fold(refused)(s => Right(Some(s)))
    slot.foreach(_.foreach(idle -= _))
    slot
