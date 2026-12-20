package scallama.cuda

/** A comparison belongs to the thread reopening the backend. Compiler and product
  * workers can outlive admission and must never inherit its mutable measurements.
  */
private[cuda] final class LoadScope[A]:
  private val local = new ThreadLocal[A]
  def value: Option[A] = Option(local.get())
  def during[B](state: A)(body: => B): B =
    val previous = value
    local.set(state)
    try body finally previous.fold(local.remove())(local.set)
