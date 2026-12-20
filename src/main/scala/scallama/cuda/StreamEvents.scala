package scallama.cuda

import scallama.backend.Closing

/** A copy stream and its untimed events, owned together. */
private[cuda] final class StreamEvents[A](marks: Int, createStream: () => A, createEvent: () => A,
    destroyStream: A => Unit, destroyEvent: A => Unit):
  private val open = new java.util.concurrent.atomic.AtomicBoolean(true)
  private val drained = new java.util.concurrent.atomic.AtomicBoolean(false)

  val (stream, events) = Closing.constructing { take =>
    val stream = take(createStream())(destroyStream)
    val events = IndexedSeq.fill(marks + 1)(take(createEvent())(destroyEvent))
    stream -> events
  }

  def close(finish: () => Unit, finishContext: () => Unit): Unit = synchronized {
    if open.getAndSet(false) then
      val destroy = events.map(e => () => destroyEvent(e)) :+ (() => destroyStream(stream))
      Closing.inOrder(((() => { finish(); drained.set(true) }) +: destroy)*)
    else if !drained.get() then
      // After stream destruction only a context fence can prove the pinned sources are idle.
      finishContext()
      drained.set(true)
  }
