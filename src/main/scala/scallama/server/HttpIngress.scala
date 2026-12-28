package scallama.server

import com.sun.net.httpserver.HttpExchange
import java.io.{IOException, InputStream, OutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CancellationException, ExecutionException, FutureTask, Semaphore, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}
import scallama.{CancelReason, WorkScope, EncoderTiming, Preparation, Rejection, ServingHeap, ServingLimits, ServingTimer}
import scala.util.Try
import scala.util.control.NonFatal

/** One permit covers reading, preparation, and the response through close. The GET
  * lane is used only for requests with no upload. Even an early refusal can block
  * while its reply is written, or while the JDK drains the unread request on close.
  */
private[server] final class HttpIngress(val limits: ServingLimits, alarm: ServingTimer.Alarm = ServingTimer.schedule, heap: ServingHeap = ServingHeap.live,
    peers: EmbeddingPeers = EmbeddingPeers(), poll: ServingTimer.Alarm = ServingTimer.every, clock: () => Long = System.nanoTime,
    pulse: ServingTimer.Alarm = ServingTimer.every):
  import HttpIngress.{data, inMessages, named}
  val memory = ServingBudget(heap, limits.responseBytes, limits.preparationBytes, limits.requestPreparation)
  // The handler runs its transfer tasks inline. Only the handler thread attempts to send headers or enters `close`.
  private enum Phase:
    case Pending, Attempted, StreamingAudio
  private final class ExchangeState:
    var phase = Phase.Pending
    var work = Option.empty[WorkScope]
    var writable = Option.empty[OutputStream]
    var ending = Option.empty[Refusal => Unit]
    val writes = WriteAlarm()
    val beat = AtomicReference(() => ())

  /** One alarm for the stream writes of an exchange. A stream writes once for each batch.
    * Arming and cancelling a timer for every write cost more than the write itself. The
    * pending alarm holds the deadline of the transfer it was armed for. When it fires, the
    * alarm expires that transfer if the transfer is still in flight. Otherwise the alarm
    * re-arms for a later transfer, or does nothing. A transfer due before the pending alarm
    * arms its own. The references are touched only while holding the lock.
    */
  private final class WriteAlarm:
    private final class Transfer(val due: Long, val work: WorkScope, val expire: Runnable)
    private val current = AtomicReference(Option.empty[Transfer])
    private val armed = AtomicReference(Option.empty[(Transfer, () => Unit)])

    def apply(work: WorkScope, delay: Long, expire: Runnable): () => Unit =
      val transfer = Transfer(clock() + delay, work, expire)
      synchronized {
        current.set(Some(transfer))
        if armed.get().forall(_._1.due > transfer.due) then arm(transfer, delay)
      }
      () => synchronized { if current.get().exists(_ eq transfer) then current.set(None) }

    private def arm(transfer: Transfer, delay: Long): Unit =
      armed.get().foreach(_._2())
      // The work deadline can move while a write is blocked. The write deadline stays fixed.
      val wait = transfer.work.remaining.min(delay)
      armed.set(Some((transfer, alarm(wait, () => fire(transfer, wait == delay)))))

    private def fire(target: Transfer, writeDue: Boolean): Unit =
      val expired = synchronized {
        if !armed.get().exists(_._1 eq target) then None
        else
          armed.set(None)
          current.get().filter { transfer =>
            val left = transfer.due - clock()
            ((transfer eq target) && writeDue) || transfer.work.cancelled || left <= 0 || { arm(transfer, left); false }
          }
      }
      expired.foreach(_.expire.run())

    def close(): Unit = synchronized {
      armed.get().foreach(_._2())
      armed.set(None)
    }

  private val exchange = ScopedValue.newInstance[ExchangeState]()
  private def pending(ex: HttpExchange) = ex.getResponseCode < 0 && (!exchange.isBound || exchange.get().phase == Phase.Pending)

  private def headers(ex: HttpExchange, status: Int, length: Long, phase: Phase = Phase.Attempted): Unit =
    WorkScope.check()
    if !pending(ex) then throw IOException("response headers already attempted")
    if exchange.isBound then exchange.get().phase = phase
    ex.sendResponseHeaders(status, length)

  def audioHeaders(ex: HttpExchange): Unit = headers(ex, 200, 0, Phase.StreamingAudio)

  def finishAudio(out: => OutputStream): Unit =
    streamWrite(out.flush())
    require(exchange.get().phase == Phase.StreamingAudio, "audio headers must precede the final flush")
    exchange.get().phase = Phase.Attempted

  private val posts = Semaphore(limits.postPermits)
  private val gets = Semaphore(limits.getPermits)

  private def transfer[A](bytes: Long)(io: => A): A =
    timed(TimeUnit.SECONDS.toNanos(limits.transferSeconds(bytes)))(io)

  private def timed[A](allowance: Long, stream: Boolean = false)(io: => A): A =
    WorkScope.check()
    val scope = WorkScope.current
    val remaining = scope.map(_.remaining).orElse {
      Option.when(exchange.isBound)(exchange.get()).flatMap(_.work).map(s => if s.cancelled then s.graceRemaining else s.remaining)
    }.getOrElse(Long.MaxValue)
    val delay = remaining.min(allowance)
    val writing = scope.filter(_ => stream && exchange.isBound)
    val why = if writing.isEmpty && remaining <= allowance then CancelReason.WorkTimeout else CancelReason.WriteTimeout
    if delay <= 0 then
      scope.foreach(_.stop(CancelReason.WorkTimeout))
      throw WorkScope.Stopped(CancelReason.WorkTimeout)
    val task = FutureTask[A](() => { WorkScope.check(); io })
    val expire: Runnable = () => if task.cancel(true) then scope.foreach(_.stop(why))
    val cancel = writing match
      case Some(work) => exchange.get().writes(work, allowance, expire)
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
    exchange.get().work = Some(scope)
    val id = java.util.UUID.randomUUID().toString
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
        else exchange.get().writable match
          case Some(out) =>
            val refusal = Refusal.of(Rejection.RequestTimeout)
            exchange.get().ending match
              case Some(end) => end(refusal)
              case None => streamWrite {
                out.write(data(Seq(refusal.json().render())).getBytes(UTF_8))
                out.flush()
              }
          case None => ()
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
      ending: Option[Refusal => Unit] = None): AnswerStream.Events = new AnswerStream.Events:
    exchange.get().ending = ending
    private val silent = AtomicInteger() // pulses since the last write
    private lazy val out =
      ex.getResponseHeaders.set("Content-Type", "text/event-stream")
      ex.getResponseHeaders.set("Cache-Control", "no-cache")
      headers(ex, 200, 0)
      exchange.get().beat.set(pulse(HttpIngress.PulseNanos, () => if silent.incrementAndGet() > 1 then ask()))
      ex.getResponseBody
    private def write(text: String, terminal: Boolean = false): Unit =
      streamWrite {
        exchange.get().writable = None
        out.write(text.getBytes(UTF_8))
        out.flush()
      }
      silent.set(0)
      if !terminal then exchange.get().writable = Some(out)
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
    finally
      state.writes.close()
      state.beat.get()()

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
        case None => refuse(ex, Refusal(404, "not_found", s"no route ${ex.getRequestURI.getPath}"))
        case Some(expected) if ex.getRequestMethod != expected => refuse(ex, Refusal(405, "method_not_allowed", s"use $expected"))
        case Some("POST") if !ready => refuse(ex, Refusal(503, "engine_unavailable", "the engine is unavailable"))
        case _ if !admitted => refuse(ex, Refusal.of(Rejection.Busy))
        case Some("GET") if !bodyless => refuse(ex, Refusal.invalid("a GET request must have no body"))
        case Some("GET") => run(Array.emptyByteArray)
        case _ if declared.exists(_ > cap) => refuse(ex, HttpIngress.tooLarge(cap))
        case _ =>
          val allowed = declared.getOrElse(cap.toLong)
          def reserve(bytes: Long) = reservation.reserve(bytes)(_ => Refusal.of(Rejection.Busy))
          val upload = try transfer(allowed)(HttpIngress.read(ex.getRequestBody, cap, declared, reserve))
            catch case _: CancellationException => Left(Refusal(408, "upload_timeout", "the upload timed out"))
          def refused(error: Refusal): Unit =
            reservation.release()
            refuse(ex, error)
          upload.fold(refused, body => watching(ex, refused(Refusal.of(Rejection.RequestTimeout))) {
            val held = body.length.toLong * 2
            reserve(held).fold(refused, _ => Preparation.during(limits, held, n => reserve(n).isRight)(run(body)))
          })
    catch
      case _: IOException | _: CancellationException => ()
      case NonFatal(e) =>
        reservation.release()
        Console.err.println(s"request failed: $e")
        if pending(ex) then Try(refuse(ex, Refusal.failure(e))): Unit
    finally
      reservation.release()
      try
        // Closing the exchange writes the final chunk. An exception that escapes the
        // handler instead makes the JDK close the connection, so the reader can detect
        // that the audio is incomplete.
        if exchange.get().phase == Phase.StreamingAudio then throw IOException("incomplete audio stream")
        try close(ex)
        catch case _: CancellationException | _: IOException => ()
      finally if admitted then lane.release()

  /** Always call `close`, even if the deadline has already interrupted the handler. The
    * JDK drains unread input here, so the interruption must cover `close` itself.
    */
  private def close(ex: HttpExchange): Unit =
    val thread = Thread.currentThread()
    val interrupted = thread.isInterrupted
    val closing = java.util.concurrent.atomic.AtomicBoolean(true)
    val cleanup = TimeUnit.SECONDS.toNanos(limits.transferSeconds(0))
    val left = exchange.get().work.fold(cleanup)(s => if s.cancelled then cleanup.min(s.graceRemaining) else cleanup.min(s.remaining))
    val cancel = alarm(left, () => closing.synchronized {
      if closing.getAndSet(false) then thread.interrupt()
    })
    try ex.close()
    finally
      closing.synchronized {
        if !closing.getAndSet(false) && !interrupted then Thread.interrupted(): Unit
      }
      cancel()

  def bytes(ex: HttpExchange, status: Int, kind: String, data: Array[Byte]): Unit = transfer(data.length) {
    WorkScope.check()
    Preparation.finished()
    ex.getResponseHeaders.set("Content-Type", kind)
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
    claim.reserve(Math.addExact(bytes, scallama.OutputHandover.storage(entries)))(_ => Refusal.of(Rejection.Busy)) match
      case Left(error) => refuse(ex, error)
      case Right(_) =>
        val scope = WorkScope.current
        val ring = scallama.OutputHandover(entries, bytes, () => scope.foreach(_.stop(CancelReason.OutputBacklog)))
        try work(ring) finally ring.close()
  }

  def respond(ex: HttpExchange, status: Int, body: ujson.Value): Unit =
    WorkScope.check()
    // Messages embeds tool arguments as JSON values, including exact integer literals.
    val text = if inMessages(ex) then scallama.tokenizer.HistoryJson.compact(body) else body.render()
    bytes(ex, status, "application/json", text.getBytes(UTF_8))

  def refuse(ex: HttpExchange, refusal: Refusal): Unit =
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
  def refuseBeforeStart(ex: HttpExchange)(error: Refusal): Boolean =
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
  def tooLarge(cap: Int): Refusal = Refusal(413, "request_too_large", s"request body exceeds $cap bytes")
  def read(in: InputStream, cap: Int, declared: Option[Long] = None,
      reserve: Long => Either[Refusal, Unit] = _ => Right(())): Either[Refusal, Array[Byte]] = EncoderTiming("http-read", 1) {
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
    @scala.annotation.tailrec def read(at: Int, next: Int): Either[Refusal, Array[Byte]] =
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
            if in.read() < 0 then Right(body(at + got)) else Left(Refusal.invalid("upload exceeds Content-Length"))
          else read(at + got, (2L * count).min(32768).toInt)
    if declared.contains(0L) then Either.cond(in.read() < 0, Array.emptyByteArray, Refusal.invalid("upload exceeds Content-Length"))
    else read(0, declared.filter(_ > 0).fold(256)(_.min(cap).toInt))
  }
