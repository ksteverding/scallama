package scallama

import scala.collection.Seq
import scallama.model.Transformer

/** Reclaim device memory from idle histories when a KV allocation fails, one at a time.
  *
  * `idle` is passed least-recently-used first: the scheduler appends sessions to it as they
  * return from a job (`idle += session` in `giveBack`) and `acquire` removes the session it
  * chooses, so the head of the sequence is the one that has been idle the longest.
  *
  * `reclaimOne` reports whether it truncated a history. Where pages are shared,
  * `SchedulerPool.reclaimIdle` checks whether that freed a physical page.
  */
private[scallama] object IdleHistories:
  /** Release the store and every slot even if a device free reports an error. */
  def release(sessions: Seq[Transformer#Session], closeStore: () => Unit): Unit = scala.util.Using.Manager { use =>
    use((() => closeStore()): AutoCloseable)
    sessions.foreach { session =>
      use((() => { session.forgetPromptOutput(); session.release() }): AutoCloseable): Unit
    }
  }.get

  def reclaimOne(idle: Seq[Transformer#Session]): Boolean =
    idle.indexWhere(_.position > 0) match
      case -1 => false
      case i  =>
        idle(i).truncate(0): Unit
        true
