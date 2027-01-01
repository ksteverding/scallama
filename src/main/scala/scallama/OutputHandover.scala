package scallama

import java.util.concurrent.CompletableFuture
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger, AtomicLong, AtomicReference, AtomicReferenceArray}
import java.util.concurrent.locks.LockSupport
import scallama.model.LensReading
import scallama.tokenizer.SampledText
import scala.annotation.tailrec
import java.io.IOException

private[scallama] enum ResponsePart:
  case Text(batch: SampledText, probabilities: Seq[TokenLogProb], readings: Seq[LensReading] = Nil)
  case Sound(samples: Array[Float])

  /** The heap this retains, counting UTF-16 code units, array and object headers and collection
    * references. Vocabulary arrays can be shared, but they are charged in full.
    */
  def bytes: Long = this match
    case Sound(samples) => ResponsePart.SoundHeader + ResponsePart.BytesPerSample * samples.length
    case Text(batch, probabilities, readings) =>
      def token(text: String, bytes: Array[Byte]) = ResponsePart.TokenOverhead + 2L * text.length + bytes.length
      val logs = probabilities.foldLeft(0L)((sum, p) => sum + token(p.text, p.bytes) +
        p.top.foldLeft(0L)((n, a) => n + token(a.text, a.bytes)))
      // The readings have a separate claim on response memory until the writer has sent them.
      ResponsePart.TextOverhead + 8L * readings.size + 2L * batch.text.length + 48L * batch.specials.size + logs

private[scallama] object ResponsePart:
  val TextOverhead = 144L
  // The allowance for a probability record, headers and references is chosen, not measured.
  val TokenOverhead = 160L
  val SoundHeader = 64L
  val BytesPerSample = 4L

/** One producer and one consumer. Publishing the cursor with release semantics makes the writes
  * to the corresponding cells visible. The reader takes a cell before transfer and returns
  * credit after the flush. The command future supplies the independent terminal cell, including
  * when the queue refuses the command. A sign of life for the client does not go through the
  * cells: it takes no credit, and the reader writes it between two parts. So a client that has
  * stopped reading holds it as it holds text.
  */
private[scallama] final class OutputHandover(entries: Int, limit: Long, backlog: () => Unit, drained: () => Unit = () => ()):
  private val reader = Thread.currentThread()
  import OutputHandover.{Closed, Progress, closedCell, empty}
  private val cells = AtomicReferenceArray(Array.fill[ResponsePart](entries)(empty))
  private val written = AtomicLong()
  private val progress = AtomicReference(Progress(0L, 0L))
  private var offeredBytes = 0L // producer-owned cumulative byte count
  private val sleeping = AtomicBoolean()
  private def wake(): Unit = if sleeping.get() then LockSupport.unpark(reader)
  private val began = AtomicBoolean()
  private val asked = AtomicBoolean()

  /** Asks the reader, from any thread, to show its client that the request is alive. */
  def ask(): Unit =
    asked.set(true)
    wake()

  /** Whether the engine has begun to read this stream's prompt; `open` says so once. */
  def opened: Boolean = began.get()
  def open(): Unit = if began.compareAndSet(false, true) then ask()
  private val promptLength = AtomicInteger(-1)
  /** The length of the prompt the engine encoded for this stream, once known. */
  def promptTokens: Int = promptLength.get()
  def promptKnown: Boolean = promptTokens >= 0
  def prompt(tokens: Int): Unit = promptLength.set(tokens)
  private def index(sequence: Long) = (sequence % entries).toInt
  private def closed() = throw IOException("output handover closed")

  /** Seals the publication cursor, then drops every queued reference. A producer that races
    * the sweep cannot install anything into a sealed cell.
    */
  def close(): Unit =
    written.getAndSet(Closed)
    (0 until entries).foreach(i => cells.set(i, closedCell))
    wake()

  def offer(part: ResponsePart): Unit = part match
    case ResponsePart.Sound(samples) =>
      // Even when the cell count is overridden to one, an empty ring can accept a whole burst of vocoder samples.
      val slice = 4096.max(Math.ceilDiv(samples.length, entries))
      val count = ((limit - ResponsePart.SoundHeader) / ResponsePart.BytesPerSample).min(slice).max(1).toInt
      if samples.length <= count then publish(part)
      else samples.grouped(count).foreach(block => publish(ResponsePart.Sound(block)))
    case text: ResponsePart.Text if text.probabilities.isEmpty && text.readings.isEmpty && text.bytes > limit =>
      // A flush (including stop-string lookbehind) may span many model passes.
      // A batch that carries probabilities or a reading is indivisible: only the producer knows their text.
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
    val state = progress.getAcquire()
    val available = limit - (offeredBytes - state.freed)
    // Claim the tail by identity. Once the reader has taken the tail for transfer, any further
    // text starts a new cell. Special fragments keep their boundaries.
    val merged = part match
      case ResponsePart.Text(batch, logs, Nil) if seq > state.consumed && batch.specials.isEmpty =>
        val i = index(seq - 1)
        cells.get(i) match
          case prior @ ResponsePart.Text(before, earlier, Nil) if before.specials.isEmpty &&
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
      val current = progress.getAcquire()
      if seq - current.consumed == entries || size > limit - (offeredBytes - current.freed) then
        if written.get() == Closed then closed()
        backlog()
        throw WorkScope.Stopped(CancelReason.OutputBacklog)
      if !cells.compareAndSet(index(seq), empty, part) || !written.compareAndSet(seq, seq + 1) then closed()
      offeredBytes += size
      wake()

  private def drain[A](reply: CompletableFuture[A], consume: ResponsePart => Unit, alive: () => Unit): A =
    reply.whenComplete((_, _) => LockSupport.unpark(reader)): Unit
    @tailrec def next(seq: Long): A =
      WorkScope.check()
      if Thread.currentThread().isInterrupted then throw InterruptedException()
      val done = reply.isDone
      val published = written.getAcquire()
      if published == Closed then closed()
      // An answer that is there already, a refusal above all, speaks for itself.
      if !done && asked.getAndSet(false) then alive()
      if published != seq then
        val i = index(seq)
        val part = cells.getAndSet(i, empty)
        consume(part)
        progress.setRelease(Progress(seq + 1, progress.getPlain().freed + part.bytes))
        drained()
        next(seq + 1)
      else if done then Futures.await(reply)
      else
        sleeping.set(true)
        if written.get() == seq && !reply.isDone && !asked.get() then
          WorkScope.current.fold(LockSupport.park(this))(_.park(this))
        sleeping.set(false)
        next(seq)
    next(progress.getPlain().consumed)

  /** @param alive shows the client that the request is alive; the reader calls it when asked (`ask`) */
  def reading[A](consume: ResponsePart => Unit, alive: () => Unit = () => ())(work: => A): A =
    OutputHandover.reading.withValue(OutputHandover.Reader(this, consume, alive))(work)

private[scallama] object OutputHandover:
  def storage(entries: Int): Long = 256L + entries * 16L
  private val Closed = -1L
  private val closedCell = ResponsePart.Sound(Array.emptyFloatArray)
  private val empty = ResponsePart.Sound(Array.emptyFloatArray)
  private final case class Progress(consumed: Long, freed: Long)
  private case class Reader(ring: OutputHandover, consume: ResponsePart => Unit, alive: () => Unit)
  private val reading = ScopedValue.newInstance[Reader]()
  def current: Option[OutputHandover] = Option.when(reading.isBound)(reading.get().ring)
  def await[A](reply: CompletableFuture[A]): A =
    if reading.isBound then
      val writer = reading.get()
      writer.ring.drain(reply, writer.consume, writer.alive)
    else Futures.await(reply)
