package scallama.model

import scallama.backend.Backend
import java.util.concurrent.atomic.AtomicReference

/** What a proposer has on the device. Where the sequences or their passes find no memory and
  * nothing else can give any, all of it is given back for good, and the target goes on without
  * drafts. The decoder worker uses it. Other threads ask only whether it is still there.
  *
  * @param what what a user is told was given back
  */
private[model] final class Dispensable[A](backend: Backend, what: String)(build: => A):
  private val loaded = AtomicReference(Option(backend.releasable(build)))
  // An allocation inside `use` can call `giveBack` on the same thread. Keep the memory until the call ends.
  private var using = false

  def held: Option[A] = loaded.get.map(_.value)

  /** Runs `work` with it, if it is still there. */
  def use(work: A => Unit): Unit = held.foreach { own =>
    using = true
    try work(own)
    finally using = false
  }

  /** Gives it back, after `before`, and says whether there was any. */
  def giveBack(before: A => Unit): Boolean = !using && {
    val own = loaded.getAndSet(None)
    own.foreach { memory =>
      Console.err.println(s"no memory for a sequence or its pass: gave back $what, continuing without drafting")
      try before(memory.value)
      finally memory.release()
    }
    own.nonEmpty
  }
