package scallama.server

import com.sun.net.httpserver.HttpExchange
import java.io.{IOException, InputStream, OutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CancellationException, ExecutionException, FutureTask, Semaphore, TimeUnit}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scallama.{CancelReason, WorkScope, EncoderTiming, Preparation, Rejection, ServingHeap, ServingLimits, ServingTimer}
import scallama.tokenizer.HistoryJson
import scala.util.Try
import scala.util.control.NonFatal
import java.util.UUID
import scala.annotation.tailrec

/** One permit covers reading, preparation, and the response through close. The GET
  * lane is used only for requests with no upload. Even an early refusal can block
  * while its reply is written, or while the JDK drains the unread request on close.
  */
private[server] final class HttpIngress(val limits: ServingLimits, alarm: ServingTimer.Alarm = ServingTimer.schedule, heap: ServingHeap = ServingHeap.live,
    peers: EmbeddingPeers = EmbeddingPeers(), poll: ServingTimer.Alarm = ServingTimer.every, clock: () => Long = System.nanoTime,
    pulse: ServingTimer.Alarm = ServingTimer.every):
  import HttpIngress.{data, inMessages, named}
  val memory = ServingBudget(heap, limits.responseBytes, limits.preparationBytes, limits.requestPreparation)

  private enum Phase:
    case Pending, Attempted, StreamingAudio
  private type HeaderAttempt = Phase.Attempted.type | Phase.StreamingAudio.type

  // Set once as each part of the response starts. Individual writes only change whether
  // the handler can still send a timeout event.
  private final case class Response(
      phase: Phase = Phase.Pending,
      work: Option[WorkScope] = None,
      ending: Option[HttpError => Unit] = None)

  /** The handler runs its transfer tasks inline. Only that thread changes the exchange, from
    * admission through close. Timers can interrupt a transfer or ask the handler to write.
    */
  private final class ExchangeState:
    private var response = Response()

    def pending: Boolean = response.phase == Phase.Pending
    // An attempt counts even if sending the headers throws before the JDK sets the status.
    def attemptHeaders(next: HeaderAttempt): Unit = response = response.copy(phase = next)
    def finishAudio(): Unit =
      require(response.phase == Phase.StreamingAudio, "audio headers must precede the final flush")
      response = response.copy(phase = Phase.Attempted)

    def checkComplete(): Unit =
      // Closing the exchange writes the final chunk. An exception that escapes the
      // handler instead makes the JDK close the connection, so the reader can detect
      // that the audio is incomplete.
      if response.phase == Phase.StreamingAudio then throw IOException("incomplete audio stream")

    // After the upload, keep the scope through close. A timeout report and close share its grace interval.
    def beginWork(scope: WorkScope): Unit = response = response.copy(work = Some(scope))
    def remaining: Long = response.work.fold(Long.MaxValue)(s => if s.cancelled then s.graceRemaining else s.remaining)

    // A timeout can end a stream only between successful transfers. A partial event or a
    // terminal event must never be followed by an error.
    private var writable = Option.empty[OutputStream]
    def beginEvents(end: Option[HttpError => Unit]): Unit = response = response.copy(ending = end)
    def writing(): Unit = writable = None
    def flushed(out: OutputStream): Unit = writable = Some(out)
    def reportTimeout(): Unit = writable.foreach { out =>
      val refusal = HttpError.of(Rejection.RequestTimeout)
      response.ending match
        case Some(end) => end(refusal)
        case None => streamWrite {
          out.write(data(Seq(refusal.json().render())).getBytes(UTF_8))
          out.flush()
        }
    }

    private val writes = WriteAlarm()
    def watchWrite(work: WorkScope, delay: Long, expire: Runnable): () => Unit = writes(work, delay, expire)
    private var stopPulse: () => Unit = () => ()
    def startPulse(tick: Runnable): Unit = stopPulse = pulse(HttpIngress.PulseNanos, tick)
    def stopTimers(): Unit =
      writes.close()
      stopPulse()

  /** One alarm for the stream writes of an exchange. A stream writes once for each batch.
    * Arming and cancelling a timer for every write cost more than the write itself. The
    * pending alarm holds the deadline of the transfer it was armed for. When it fires, the
    * alarm expires that transfer if the transfer is still in flight. Otherwise the alarm
    * re-arms for a later transfer, or does nothing. A transfer due before the pending alarm
    * arms its own. The handler and timer hold this object's lock to change or inspect
    * either reference. The timer calls `expire` after releasing the lock.
    */
  private final class WriteAlarm:
    private final class Transfer(val due: Long, val work: WorkScope, val expire: Runnable)
    private final class Armed(val target: Transfer, val cancel: () => Unit)
    private var current = Option.empty[Transfer]
    private var armed = Option.empty[Armed]

    def apply(work: WorkScope, delay: Long, expire: Runnable): () => Unit =
      val transfer = Transfer(clock() + delay, work, expire)
      synchronized {
        current = Some(transfer)
        if armed.forall(_.target.due > transfer.due) then arm(transfer, delay)
      }
      () => synchronized { if current.exists(_ eq transfer) then current = None }

    private def arm(transfer: Transfer, delay: Long): Unit =
      armed.foreach(_.cancel())
      // The work deadline can move while a write is blocked. The write deadline stays fixed.
      val wait = transfer.work.remaining.min(delay)
      armed = Some(Armed(transfer, alarm(wait, () => fire(transfer, wait == delay))))

    private def fire(target: Transfer, writeDue: Boolean): Unit =
      val expired = synchronized {
        armed match
          case Some(pending) if pending.target eq target =>
            armed = None
            current match
              case active @ Some(transfer) =>
                val left = transfer.due - clock()
                if ((transfer eq target) && writeDue) || transfer.work.cancelled || left <= 0 then active
                else
                  arm(transfer, left)
                  None
              case None => None
          case _ => None
      }
      expired.foreach(_.expire.run())

    def close(): Unit = synchronized {
      armed.foreach(_.cancel())
      armed = None
    }

  private val exchange = ScopedValue.newInstance[ExchangeState]()
  private def pending(ex: HttpExchange) = ex.getResponseCode < 0 && (!exchange.isBound || exchange.get().pending)

  private def headers(ex: HttpExchange, status: Int, length: Long, phase: HeaderAttempt = Phase.Attempted): Unit =
    WorkScope.check()
    if !pending(ex) then throw IOException("response headers already attempted")
    if exchange.isBound then exchange.get().attemptHeaders(phase)
    ex.sendResponseHeaders(status, length)

  def audioHeaders(ex: HttpExchange): Unit = headers(ex, 200, 0, Phase.StreamingAudio)

  def finishAudio(out: => OutputStream): Unit =
    streamWrite(out.flush())
    exchange.get().finishAudio()

  private val posts = Semaphore(limits.postPermits)
  private val gets = Semaphore(limits.getPermits)

  private def transfer[A](bytes: Long)(io: => A): A =
    timed(TimeUnit.SECONDS.toNanos(limits.transferSeconds(bytes)))(io)

  private def timed[A](allowance: Long, stream: Boolean = false)(io: => A): A =
    WorkScope.check()
    val scope = WorkScope.current
    val remaining = scope.fold(if exchange.isBound then exchange.get().remaining else Long.MaxValue)(_.remaining)
    val delay = remaining.min(allowance)
    val writing = scope.filter(_ => stream && exchange.isBound)
    val why = if writing.isEmpty && remaining <= allowance then CancelReason.WorkTimeout else CancelReason.WriteTimeout
    if delay <= 0 then
      scope.foreach(_.stop(CancelReason.WorkTimeout))
      throw WorkScope.Stopped(CancelReason.WorkTimeout)
    val task = FutureTask[A](() => { WorkScope.check(); io })
    val expire: Runnable = () => if task.cancel(true) then scope.foreach(_.stop(why))
    val cancel = writing match
      case Some(work) => exchange.get().watchWrite(work, allowance, expire)
      case None => alarm(delay, expire)
    try
      task.run()
      try task.get() catch
        case e: ExecutionException => throw e.getCause
        case e: CancellationException =>
          scope.foreach { s => s.stop(why); s.check() }
          throw e
    finally cancel()

  private def watching(ex: HttpExchange, timeout: => Unit)(work: => Unit): Unit =
    val scope = WorkScope(TimeUnit.SECONDS.toNanos(limits.workSeconds), clock)
    exchange.get().beginWork(scope)
    val id = UUID.randomUUID().toString
    ex.getResponseHeaders.set("X-Request-Id", id)
    val endWork = scope.expireBy(alarm)
    try scope.run {
      peers.watching(ex.getLocalAddress, ex.getRemoteAddress) { gone =>
        val end = if gone eq EmbeddingPeer.Live then () => () else
          poll(TimeUnit.MILLISECONDS.toNanos(limits.peerPollMillis).min(scope.remaining).max(1L), () => if gone() then scope.stop(CancelReason.PeerGone))
        try work
        catch case e: IOException =>
          scope.stop(CancelReason.WriteFailed)
          throw e
        finally end()
      }
    }
    catch
      case WorkScope.Stopped(CancelReason.WorkTimeout) =>
        if pending(ex) then timeout
        else exchange.get().reportTimeout()
    finally
      endWork()
      scope.reason.foreach(r => Console.err.println(s"response cancelled request_id=$id reason=${r.tag}"))

  /** Each alarm covers only the transfer in progress, including the headers and the flush.
    * The writes of a stream during its work share the exchange's write alarm. A report
    * written after the work has ended has its own alarm, for the grace interval.
    */
  def streamWrite(io: => Unit): Unit =
    timed(TimeUnit.SECONDS.toNanos(limits.streamWriteSeconds), stream = true)(io)

  /** The server-sent events of an exchange. The handler alone writes. `ask` makes the
    * handler call `alive`. A pulse calls `ask` when it finds that nothing was written
    * since the pulse before, whether the model is reading or its text is held back. A
    * route may supply another sign of life in place of the comment.
    */
  def events(ex: HttpExchange, ask: () => Unit = () => (), keepAlive: Option[() => Unit] = None,
      ending: Option[HttpError => Unit] = None): AnswerStream.Events = new AnswerStream.Events:
    exchange.get().beginEvents(ending)
    // The timer counts pulses. The handler resets the count after each successful write.
    private val silent = AtomicInteger()
    private lazy val out =
      ex.getResponseHeaders.set("Content-Type", "text/event-stream")
      ex.getResponseHeaders.set("Cache-Control", "no-cache")
      headers(ex, 200, 0)
      exchange.get().startPulse(() => if silent.incrementAndGet() > 1 then ask())
      ex.getResponseBody
    private def write(text: String, terminal: Boolean = false): Unit =
      streamWrite {
        exchange.get().writing()
        out.write(text.getBytes(UTF_8))
        out.flush()
      }
      silent.set(0)
      if !terminal then exchange.get().flushed(out)
    def apply(line: String): Unit = write(data(Seq(line)))
    override def end(lines: Seq[String]): Unit = write(data(lines), terminal = true)
    override def event(name: String, data: String): Unit = write(named(name, data))
    override def endEvent(name: String, data: String): Unit = write(named(name, data), terminal = true)
    // The first call sends the headers alone.
    override def alive(): Unit =
      if pending(ex) then write("")
      else if silent.get() > 1 then keepAlive.fold(write(": keep-alive\n\n"))(_())

  def handle(ex: HttpExchange, method: Option[String], ready: => Boolean)(run: Array[Byte] => Unit): Unit =
    val state = ExchangeState()
    try ScopedValue.where(exchange, state).run(() => admit(ex, method, ready)(run))
    finally state.stopTimers()

  private def admit(ex: HttpExchange, method: Option[String], ready: => Boolean)(run: Array[Byte] => Unit): Unit =
    val headers = ex.getRequestHeaders
    val declared = Option(headers.getFirst("Content-Length")).flatMap(_.toLongOption)
    val bodyless = declared.forall(_ == 0) && !headers.containsKey("Transfer-Encoding")
    val lane = if method.contains("GET") && ex.getRequestMethod == "GET" && bodyless then gets else posts
    val embedding = EmbeddingEndpoint.values.exists(_.path == ex.getRequestURI.getPath)
    val bodyCap = if embedding then limits.bodyBytes.min(EmbeddingEndpoint.BodyBytes) else limits.bodyBytes
    val cap = bodyCap.min((limits.requestPreparation / 2).min(Int.MaxValue).toInt)
    val reservation = memory.preparation()
    val admitted = lane.tryAcquire()
    try
      method match
        case None => refuse(ex, HttpError(404, "not_found", s"no route ${ex.getRequestURI.getPath}"))
        case Some(expected) if ex.getRequestMethod != expected => refuse(ex, HttpError(405, "method_not_allowed", s"use $expected"))
        case Some("POST") if !ready => refuse(ex, HttpError(503, "engine_unavailable", "the engine is unavailable"))
        case _ if !admitted => refuse(ex, HttpError.of(Rejection.Busy))
        case Some("GET") if !bodyless => refuse(ex, HttpError.invalid("a GET request must have no body"))
        case Some("GET") => run(Array.emptyByteArray)
        case _ if declared.exists(_ > cap) => refuse(ex, HttpIngress.tooLarge(cap))
        case _ =>
          val allowed = declared.getOrElse(cap.toLong)
          def reserve(bytes: Long) = reservation.reserve(bytes)(_ => HttpError.of(Rejection.Busy))
          val upload = try transfer(allowed)(HttpIngress.read(ex.getRequestBody, cap, declared, reserve))
            catch case _: CancellationException => Left(HttpError(408, "upload_timeout", "the upload timed out"))
          def refused(error: HttpError): Unit =
            reservation.release()
            refuse(ex, error)
          upload.fold(refused, body => watching(ex, refused(HttpError.of(Rejection.RequestTimeout))) {
            val held = body.length.toLong * 2
            reserve(held).fold(refused, _ => Preparation.during(limits, held, n => reserve(n).isRight)(run(body)))
          })
    catch
      case _: IOException | _: CancellationException => ()
      case NonFatal(e) =>
        reservation.release()
        Console.err.println(s"request failed: $e")
        if pending(ex) then Try(refuse(ex, HttpError.failure(e))): Unit
    finally
      reservation.release()
      try
        exchange.get().checkComplete()
        try close(ex)
        catch case _: CancellationException | _: IOException => ()
      finally if admitted then lane.release()

  /** Always call `close`, even if the deadline has already interrupted the handler. The
    * JDK drains unread input here, so the interruption must cover `close` itself.
    */
  private def close(ex: HttpExchange): Unit =
    val thread = Thread.currentThread()
    val interrupted = thread.isInterrupted
    val closing = AtomicBoolean(true)
    val cleanup = TimeUnit.SECONDS.toNanos(limits.transferSeconds(0))
    val left = cleanup.min(exchange.get().remaining)
    val cancel = alarm(left, () => closing.synchronized {
      if closing.getAndSet(false) then thread.interrupt()
    })
    try ex.close()
    finally
      closing.synchronized {
        if !closing.getAndSet(false) && !interrupted then Thread.interrupted(): Unit
      }
      cancel()

  /** Sends `data`. The headers `more` belong to it: they are set here, once it is there, so that an answer that could
    * not be made leaves none of them on the error that is sent instead.
    */
  def bytes(ex: HttpExchange, status: Int, kind: String, data: Array[Byte], more: (String, String)*): Unit = transfer(data.length) {
    WorkScope.check()
    Preparation.finished()
    ex.getResponseHeaders.set("Content-Type", kind)
    more.foreach(ex.getResponseHeaders.set(_, _))
    // The answer to a HEAD request is its headers. Claude Code asks for /api/hello at each start.
    if ex.getRequestMethod == "HEAD" then headers(ex, status, -1)
    else
      headers(ex, status, data.length)
      val out = ex.getResponseBody
      // The JDK retains a per-connection buffer twice its largest write.
      val chunk = 32 * 1024
      (0 until data.length by chunk).foreach(i => out.write(data, i, chunk.min(data.length - i)))
      out.flush()
  }

  def streaming(ex: HttpExchange)(work: scallama.OutputHandover => Unit): Unit = memory.during { claim =>
    val bytes = limits.handoverBytes
    val entries = limits.handoverEntries
    claim.reserve(Math.addExact(bytes, scallama.OutputHandover.storage(entries)))(_ => HttpError.of(Rejection.Busy)) match
      case Left(error) => refuse(ex, error)
      case Right(_) =>
        val scope = WorkScope.current
        val ring = scallama.OutputHandover(entries, bytes, () => scope.foreach(_.stop(CancelReason.OutputBacklog)))
        try work(ring) finally ring.close()
  }

  def respond(ex: HttpExchange, status: Int, body: ujson.Value): Unit =
    WorkScope.check()
    // Messages embeds tool arguments as JSON values, including exact integer literals.
    val text = if inMessages(ex) then HistoryJson.compact(body) else body.render()
    bytes(ex, status, "application/json", text.getBytes(UTF_8))

  def refuse(ex: HttpExchange, refusal: HttpError): Unit =
    if refusal.code == Rejection.Busy.code || refusal.code == Rejection.QueueTimeout.code ||
        refusal.code == "capacity_exhausted" then
      ex.getResponseHeaders.set("Retry-After", limits.retrySeconds.toString)
    ex.getResponseHeaders.set("Connection", "close")
    if inMessages(ex) then
      // Its clients ask again after a 500, up to ten times.
      if refusal.code == "tool_call_missing" then ex.getResponseHeaders.set("x-should-retry", "false")
      respond(ex, refusal.status, refusal.messages)
    else respond(ex, refusal.status, refusal.json(native = ex.getRequestURI.getPath == EmbeddingEndpoint.Ollama.path))

  /** Refuses a stream that has not started yet. Returns true if the refusal was written. */
  def refuseBeforeStart(ex: HttpExchange)(error: HttpError): Boolean =
    val pending = ex.getResponseCode < 0
    if pending then refuse(ex, error)
    pending

private[server] object HttpIngress:
  /** Whether the exchange belongs to the Messages protocol, which has its own error form. */
  private def inMessages(ex: HttpExchange): Boolean = AgentRoutes.Messages.contains(ex.getRequestURI.getPath)
  private def data(lines: Seq[String]): String = lines.iterator.map(s => s"data: $s\n\n").mkString
  private def named(name: String, data: String): String = s"event: $name\ndata: $data\n\n"
  /** A silent stream gets a comment after one to two of these intervals, well before a
    * client's or a proxy's idle limit (often 30 to 60 s).
    */
  val PulseNanos: Long = TimeUnit.SECONDS.toNanos(10)
  def tooLarge(cap: Int): HttpError = HttpError(413, "request_too_large", s"request body exceeds $cap bytes")
  def read(in: InputStream, cap: Int, declared: Option[Long] = None,
      reserve: Long => Either[HttpError, Unit] = _ => Right(())): Either[HttpError, Array[Byte]] = EncoderTiming("http-read", 1) {
    val chunks = Vector.newBuilder[Array[Byte]]
    def body(length: Int): Array[Byte] =
      val out = new Array[Byte](length)
      chunks.result().foldLeft(0) { (at, chunk) =>
        val n = chunk.length.min(length - at)
        System.arraycopy(chunk, 0, out, at, n)
        at + n
      }
      out

    // A declared length needs one claim. A chunked upload grows from a small first read,
    // and it reserves each buffer and the final contiguous body before allocating them.
    @tailrec def read(at: Int, next: Int): Either[HttpError, Array[Byte]] =
      val count = next.min(cap - at)
      if count == 0 then Either.cond(in.read() < 0, body(at), tooLarge(cap))
      else reserve(2L * (at + count)) match
        case Left(error) => Left(error)
        case Right(_) =>
          val chunk = new Array[Byte](count)
          val got = in.readNBytes(chunk, 0, count)
          chunks += chunk
          if got < count then Right(body(at + got))
          else if declared.contains((at + got).toLong) then
            if in.read() < 0 then Right(body(at + got)) else Left(HttpError.invalid("upload exceeds Content-Length"))
          else read(at + got, (2L * count).min(32768).toInt)
    if declared.contains(0L) then Either.cond(in.read() < 0, Array.emptyByteArray, HttpError.invalid("upload exceeds Content-Length"))
    else read(0, declared.filter(_ > 0).fold(256)(_.min(cap).toInt))
  }
