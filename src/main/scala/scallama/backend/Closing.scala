package scallama.backend

import scala.util.Using

/** Release every owner in dependency order, preserving the failure and suppressed errors. */
private[scallama] object Closing:
  def inOrder(steps: (() => Unit)*): Unit = Using.Manager { use =>
    steps.reverseIterator.foreach { step =>
      val cleanup: AutoCloseable = () => step()
      use(cleanup): Unit
    }
  }.get

  def all(owners: Iterable[AutoCloseable]): Unit = inOrder(owners.iterator.map(o => () => o.close()).toSeq*)

  /** Until the constructor publishes its owner, each acquired resource has a
    * rollback action. Successful construction transfers them to the normal close.
    */
  final class Acquisition private[Closing] (steps: scala.collection.mutable.Stack[() => Unit]):
    def apply[A](owner: A)(release: A => Unit): A =
      steps.push(() => release(owner))
      owner

  @scala.annotation.nowarn("msg=Catching Throwable")
  def constructing[A](build: Acquisition => A): A =
    val steps = scala.collection.mutable.Stack.empty[() => Unit]
    try build(Acquisition(steps))
    catch case cause: Throwable =>
      try inOrder(steps.toSeq*)
      catch case error: Throwable => if error ne cause then cause.addSuppressed(error)
      throw cause
    finally steps.clear()

/** Something built in device memory that it shares with nothing else, so that `release` gives all of it back
  * (`Backend.releasable`). It is not used after that.
  */
private[scallama] final class Releasable[+A](val value: A)(undo: => Unit):
  def release(): Unit = undo
