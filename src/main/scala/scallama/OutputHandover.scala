package scallama

import java.util.concurrent.CompletableFuture
import java.util.concurrent.atomic.{AtomicBoolean, AtomicLong, AtomicReferenceArray}
import java.util.concurrent.locks.LockSupport
import scallama.tokenizer.SampledText
import scala.annotation.tailrec

private[scallama] enum ResponsePart:
  case Text(batch: SampledText, probabilities: Seq[TokenLogProb])
  case Sound(samples: Array[Float])

  /** Retained heap, counting UTF-16, array and object headers and collection references.
    * Vocabulary arrays can be shared but are charged in full.
    */
  def bytes: Long = this match
    case Sound(samples) => ResponsePart.SoundHeader + ResponsePart.BytesPerSample * samples.length
    case Text(batch, probabilities) =>
      def token(text: String, bytes: Array[Byte]) = 160L + 2L * text.length + bytes.length
      val logs = probabilities.foldLeft(0L)((sum, p) => sum + token(p.text, p.bytes) +
        p.top.foldLeft(0L)((n, a) => n + token(a.text, a.bytes)))
      ResponsePart.TextOverhead + 2L * batch.text.length + 48L * batch.specials.size + logs

private[scallama] object ResponsePart:
  val TextOverhead = 144L
  val SoundHeader = 64L
  val BytesPerSample = 4L

/** Single producer and single consumer. Release-publishing a cursor makes the corresponding
  * cell writes visible. The reader takes the cell before transfer and returns credit after flush.
  * The command future supplies the independent terminal cell, including on queue refusal.
  */
private[scallama] final class OutputHandover(entries: Int, limit: Long, backlog: () => Unit):
  private val reader = Thread.currentThread()
  import OutputHandover.{Closed, closedCell, empty}
  private val cells = AtomicReferenceArray(Array.fill[ResponsePart](entries)(empty))
  private val written = AtomicLong()
  private val consumed = AtomicLong()
  private val freed = AtomicLong()
  private var offeredBytes = 0L // producer-owned cumulative byte count
  private val sleeping = AtomicBoolean()
  private def wake(): Unit = if sleeping.get() then LockSupport.unpark(reader)
  private def index(sequence: Long) = (sequence % entries).toInt
  private def closed() = throw java.io.IOException("output handover closed")

  /** Seals the publication cursor, then drops every queued reference. A producer
    * racing the sweep cannot install anything into a sealed cell.
    */
  def close(): Unit =
    written.getAndSet(Closed)
    (0 until entries).foreach(i => cells.set(i, closedCell))
    wake()

  def offer(part: ResponsePart): Unit = part match
    case ResponsePart.Sound(samples) =>
      // Even a one-cell override can accept a whole vocoder burst when empty.
      val slice = 4096.max(Math.ceilDiv(samples.length, entries))
      val count = ((limit - ResponsePart.SoundHeader) / ResponsePart.BytesPerSample).min(slice).max(1).toInt
      if samples.length <= count then publish(part)
      else samples.grouped(count).foreach(block => publish(ResponsePart.Sound(block)))
    case text: ResponsePart.Text if text.probabilities.isEmpty && text.bytes > limit =>
      // A flush (including stop-string lookbehind) may span many model passes.
      // A batch carrying probabilities is indivisible: only the producer knows their text.
      def split(batch: SampledText): Unit =
        val piece = ResponsePart.Text(batch, Nil)
        if piece.bytes <= limit || batch.text.length <= 2 then publish(piece)
        else
          val mid = batch.text.length / 2
          val cut = if Character.isLowSurrogate(batch.text(mid)) then mid + 1 else mid
          split(batch.slice(0, cut))
          split(batch.slice(cut, batch.text.length))
      if text.batch.text.nonEmpty then split(text.batch)
    case _ => publish(part)

  private def publish(part: ResponsePart): Unit =
    val seq = written.get()
    if seq == Closed then closed()
    val size = part.bytes
    val available = limit - (offeredBytes - freed.getAcquire())
    // Claim the tail by identity. Once the reader takes it for transfer, any
    // further text starts a new cell. Special fragments keep their boundaries.
    val merged = part match
      case ResponsePart.Text(batch, logs) if seq > consumed.getAcquire() && batch.specials.isEmpty =>
        val i = index(seq - 1)
        cells.get(i) match
          case prior @ ResponsePart.Text(before, earlier) if before.specials.isEmpty &&
              before.text.isEmpty == batch.text.isEmpty && earlier.isEmpty == logs.isEmpty &&
              size - ResponsePart.TextOverhead <= available && prior.bytes + size <= 8192 =>
            val joined = ResponsePart.Text(SampledText(before.text + batch.text), earlier ++ logs)
            cells.compareAndSet(i, prior, joined)
          case _ => false
      case _ => false
    if merged then
      offeredBytes += size - ResponsePart.TextOverhead
      if written.get() == Closed then closed()
    else
      if seq - consumed.getAcquire() == entries || size > available then
        if written.get() == Closed then closed()
        backlog()
        throw WorkScope.Stopped(CancelReason.OutputBacklog)
      if !cells.compareAndSet(index(seq), empty, part) || !written.compareAndSet(seq, seq + 1) then closed()
      offeredBytes += size
      wake()

  private def drain[A](reply: CompletableFuture[A], consume: ResponsePart => Unit): A =
    reply.whenComplete((_, _) => LockSupport.unpark(reader)): Unit
    @tailrec def next(seq: Long): A =
      WorkScope.check()
      if Thread.currentThread().isInterrupted then throw InterruptedException()
      val done = reply.isDone
      val published = written.getAcquire()
      if published == Closed then closed()
      if published != seq then
        val i = index(seq)
        val part = cells.getAndSet(i, empty)
        consume(part)
        freed.setRelease(freed.getPlain() + part.bytes)
        consumed.setRelease(seq + 1)
        next(seq + 1)
      else if done then Futures.await(reply)
      else
        sleeping.set(true)
        if written.get() == seq && !reply.isDone then
          WorkScope.current.fold(LockSupport.park(this))(_.park(this))
        sleeping.set(false)
        next(seq)
    next(consumed.getPlain())

  def reading[A](consume: ResponsePart => Unit)(work: => A): A =
    OutputHandover.reading.withValue(OutputHandover.Reader(this, consume))(work)

private[scallama] object OutputHandover:
  def storage(entries: Int): Long = 256L + entries * 16L
  private val Closed = -1L
  private val closedCell = ResponsePart.Sound(Array.emptyFloatArray)
  private val empty = ResponsePart.Sound(Array.emptyFloatArray)
  private case class Reader(ring: OutputHandover, consume: ResponsePart => Unit)
  private val reading = ScopedValue.newInstance[Reader]()
  def current: Option[OutputHandover] = Option.when(reading.isBound)(reading.get().ring)
  def await[A](reply: CompletableFuture[A]): A =
    if reading.isBound then
      val writer = reading.get()
      writer.ring.drain(reply, writer.consume)
    else Futures.await(reply)
