package scallama.backend

import scala.util.Using
import scala.annotation.nowarn
import scala.collection.mutable

/** Release every owner in dependency order, preserving the failure and suppressed errors. */
private[scallama] object Closing:
  def inOrder(steps: (() => Unit)*): Unit = Using.Manager { use =>
    steps.reverseIterator.foreach { step =>
      val cleanup: AutoCloseable = () => step()
      use(cleanup): Unit
    }
  }.get

  def all(owners: Iterable[AutoCloseable]): Unit = inOrder(owners.iterator.map(o => () => o.close()).toSeq*)

  /** Until a constructor publishes its owner, every resource it acquires has a rollback action.
    * If construction succeeds, the normal close takes over those actions.
    */
  final class Acquisition private[Closing] (steps: mutable.Stack[() => Unit]):
    def apply[A](owner: A)(release: A => Unit): A =
      steps.push(() => release(owner))
      owner

  @nowarn("msg=Catching Throwable")
  def constructing[A](build: Acquisition => A): A =
    val steps = mutable.Stack.empty[() => Unit]
    try build(Acquisition(steps))
    catch case cause: Throwable =>
      try inOrder(steps.toSeq*)
      catch case error: Throwable => if error ne cause then cause.addSuppressed(error)
      throw cause
    finally steps.clear()

/** Something built in device memory, sharing that memory with nothing else, so that `release`
  * returns all of that memory (`Backend.releasable`). It is not used after that.
  */
private[scallama] final class Releasable[+A](val value: A)(undo: => Unit):
  def release(): Unit = undo
