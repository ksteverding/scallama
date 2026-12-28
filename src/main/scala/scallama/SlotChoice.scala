package scallama

import scallama.model.Transformer
import scala.collection.mutable

/** Which slot a request takes. The scheduler's thread owns this object and `idle`: the
  * slots that nobody uses, with the one that has been idle longest first.
  *
  * @param saved whether a slot holds the final scores of a command's prompt
  * @param forks whether a prompt gets what it shares with another slot's text wherever that
  *              text is read (`PrefixForks`)
  */
private final class SlotChoice[M <: Transformer & Singleton](val model: M)(idle: mutable.Buffer[model.Session], saved: (Command, model.Session) => Boolean, forks: Boolean):
  /** For each session, where the last turn ends in the prompt that the slot read last,
    * when that prompt has turns.
    */
  private val turns = mutable.WeakHashMap.empty[model.Session, Int]

  /** `session` begins the prompt of `command`. */
  def begins(command: Command, session: model.Session): Unit =
    turns.updateWith(session)(_ => command.generating.flatMap(_.turnsEnd)): Unit

  /** Whether the conversation in `session` continues when its first `kept` positions stay.
    * It does when they hold every turn of the prompt that the session read last. What came
    * after them was an answer, which the next prompt has in other words or leaves out.
    */
  def goesOn(session: model.Session, kept: Int): Boolean = turns.get(session).exists(kept >= _)

  /** Takes a slot for `command` out of `idle`, or takes `another` that is made for it. It
    * gives no slot when there is neither, or gives the reason why there is none.
    *
    * An idle session with usable final scores takes precedence. Next comes a slot that the
    * prompt continues or largely repeats (the two share at least half of the shorter one),
    * so that conversations find their cache. Other prompts get an unused session, or a new
    * one while slots remain. If neither is available, they replace the idle session that
    * shares most with them. Among equals, the least recently used is replaced. A slot shares
    * only with the salt of the request that its history belongs to. Another client's salt
    * looks like an empty prefix, and an empty cache has no salt of its own.
    *
    * With `forks`, a long beginning that many prompts share makes no slot better. Only a
    * prompt that continues after the last turn of a slot's prompt continues that slot. As a
    * last resort, the session that has been idle longest is replaced.
    */
  def take(command: Command)(another: => Either[Rejection, Option[model.Session]]): Either[Rejection, Option[model.Session]] =
    val prompt = command.inputs
    val salt   = CacheSalt.saltOf(command)
    def common(s: model.Session) = if CacheSalt.usable(s, salt) then s.history.boundPrefix(prompt, command.sourceKeys) else 0
    def repeats(s: model.Session) = s.position > 0 && s.history.cacheSalt == salt && common(s) * 2 >= Math.min(s.position, prompt.length)
    def best = idle.maxByOption(common) // computed again on each call
    def continued = if !forks then best.filter(repeats) else idle.filter(s => turns.get(s).fold(repeats(s))(common(s) >= _)).maxByOption(common)
    val chosen = idle.find(s => CacheSalt.usable(s, salt) && saved(command, s)).orElse(continued).orElse(idle.find(_.position == 0))
    val slot = chosen.fold(another)(s => Right(Some(s))) match
      case made @ Right(Some(_)) => made
      case refused               => (if forks then idle.headOption else best).fold(refused)(s => Right(Some(s)))
    slot.foreach(_.foreach(idle -= _))
    slot
