package scallama

import java.util.concurrent.{BlockingQueue, CompletableFuture}
import scala.collection.mutable
import scala.util.control.NonFatal
import scallama.backend.{Backend, CpuBackend, StartProgress}
import scallama.cuda.{CudaDevices, CudaError}
import scallama.gguf.GgufFile
import scallama.model.{ModelConfig, TextEncoder}
import scallama.tokenizer.Tokenizer
import scala.annotation.nowarn
import scala.util.Using

/** Whole texts use the engine's FIFO queue and model thread. Adjacent ready requests may
  * share one packed pass, up to the configured parallelism. Queries and shutdown remain
  * barriers in the queue.
  */
private final class EncoderWorker(file: GgufFile, config: ModelConfig, tokenizer: Tokenizer, context: Int, options: EngineOptions):
  import EncoderWorker.{attempt, optional, run}

  private def prepare(encoder: TextEncoder): Unit =
    val report = options.preparing
    optional("product trials")(report.during(StartProgress.Step.Trials)(encoder.calibrate(options.measuring)))
    val limit = context.min(16)
    optional("warm-up")(report.during(StartProgress.Step.EncoderWarmup, Some(config.layers.toLong)) {
      val ids = EmbeddingRequests.tokens(tokenizer, Seq("The red book was on the bench by the lake when we left."), limit, limit, truncate = true)
      ids.foreach(texts => encoder.warmup(texts.head, report))
    })

  private def description(service: EncoderService): Seq[String] =
    attempt(service.available.toSeq.flatMap(_.describe)) match
      case Right(lines) => lines
      case Left(CudaError.Terminal(e)) =>
        service.retire(e)
        Seq(e.getMessage)
      case Left(e) => Seq(s"Encoder measurements unavailable: ${e.getMessage}")

  def serve(backend: Backend, inbox: BlockingQueue[Command], release: () => Unit, onUnavailable: () => Unit)(
      ready: (EncoderService, Seq[String]) => Unit): Unit = Using.Manager { use =>
    val first = options.preparing.during(StartProgress.Step.Weights)(TextEncoder(backend, file, config))
    val service = EncoderService(first, () => TextEncoder.processor(use(CpuBackend()), file, config), context, release, onUnavailable,
      stable = options.stableBatching)
    try prepare(first)
    catch case CudaError.Terminal(e) => service.retire(e)
    val lines = description(service)
    ready(service, service.name +: lines)
    val wake = () => {
      inbox.offer(Command.BetweenPasses(() => CudaError.faultOf(backend).foreach(service.retire), new CompletableFuture()))
      ()
    }
    CudaError.waking(backend, wake)(run(inbox, options.parallel, service.embed, onUnavailable))
  }.get

private object EncoderWorker:
  /** Optional work can lose a race for host or device memory after weights fit. */
  def attempt[A](work: => A): Either[Throwable, A] =
    try Right(work)
    catch
      case e: OutOfMemoryError => Left(e)
      case NonFatal(e) => Left(e)

  def optional(what: String)(work: => Unit): Unit =
    attempt(work).left.foreach {
      case CudaError.Terminal(e) => throw e
      case e => Console.err.println(s"Skipping encoder $what: ${e.getMessage}")
    }

  def device(asked: Device, embeds: Boolean): Device =
    if asked != Device.Auto || !embeds then asked
    else CudaDevices.available.fold(why => {
      VectorModule.cpuServer()
      Console.err.println(s"Using the processor for embeddings: $why")
      Device.Cpu
    }, _ => Device.Cuda)

  private def fatalOf(error: Throwable): Boolean = error match
    case _: VirtualMachineError => true
    case CudaError.Terminal(_) => true
    case _ => false

  private def isEncode(entry: Command): Boolean = entry.pending match
    case Some(_: Command.Encode) => true
    case _                       => false

  /** The worker tracks every command it removes, even if it fails before the batch is complete. */
  private final class Inbox(queue: BlockingQueue[Command], parallel: Int):
    private val inFlight = mutable.Set.empty[Command]

    private def own(command: Command): Command =
      inFlight += command
      command

    def take(): Command = own(queue.take())

    def batch(first: Command): Seq[Command.Encode] =
      val group = queue.synchronized {
        val rest = Iterator.fill(parallel - 1)(Option(queue.peek())).takeWhile(_.exists(isEncode)).map(_ => own(queue.remove()))
        first +: rest.toVector
      }
      group.flatMap(activate)

    // A reservation can expire between the peek and activation. Keep its request until activation settles it.
    private def activate(entry: Command): Option[Command.Encode] =
      val member = entry.pending.collect { case c: Command.Encode => c }
      member.foreach(own)
      val started = entry.activate()
      if member.forall(_ ne entry) then inFlight -= entry
      if started then member
      else
        member.foreach(inFlight -= _)
        None

    def guarded(commands: Seq[Command])(work: => Unit): Unit =
      try work
      catch
        case fatal if fatalOf(fatal) => throw fatal
        case NonFatal(error) => commands.foreach(_.fail(error))
      inFlight --= commands

    def failQueries(error: Throwable): Unit =
      inFlight.foreach {
        case Command.BetweenPasses(_, reply) => reply.completeExceptionally(error): Unit
        case _ => ()
      }

    def abandon(): Unit =
      inFlight.foreach(_.abandon(Rejection.Closed))
      Iterator.continually(Option(queue.poll())).takeWhile(_.isDefined).flatten.foreach(_.abandon(Rejection.Closed))

  type Embed = Seq[Array[Int]] => Either[Rejection, Seq[Embedding]]

  // Any failure of the worker, fatal ones included, answers every waiting caller before it continues.
  @nowarn("msg=Catching Throwable")
  def run(inbox: BlockingQueue[Command], parallel: Int, embed: Embed, onFatal: () => Unit = () => ()): Unit =
    val queue = Inbox(inbox, parallel)
    try
      Iterator.continually(queue.take()).takeWhile(_ != Command.Shutdown).foreach {
        case first if isEncode(first) =>
          val active = queue.batch(first)
          try queue.guarded(active) {
            if EncoderTiming.enabled then active.foreach(c => EncoderTiming.elapsed("queue", c.texts.size, c.enqueued))
            deliver(active, embed)
          }
          finally active.foreach(_.releaseEmbedding())
        case command @ Command.BetweenPasses(work, reply) =>
          queue.guarded(Seq(command)) {
            work()
            reply.complete(Right(())): Unit
          }
        case other => queue.guarded(Seq(other))(other.reject(Rejection.Unsupported("the text encoder only serves embeddings")))
      }
    catch case error: Throwable =>
      onFatal()
      queue.failQueries(error)
      throw error
    finally queue.abandon()

  // Once a pass stops, a cancelled caller need not keep its claim through a retry of the other requests.
  private def pending(group: Seq[Command.Encode]): Seq[Command.Encode] =
    val (gone, live) = group.partition(_.cancelled)
    gone.foreach(_.releaseEmbedding())
    live

  private def deliver(group: Seq[Command.Encode], embed: Embed): Unit =
    val live = pending(group)
    if live.nonEmpty then
      try EmbeddingCancellation.during(() => live.exists(_.cancelled), () => live.foreach(_.progressed())) {
        val texts = if live.sizeIs == 1 then live.head.texts else live.flatMap(_.texts)
        embed(texts) match
          case Left(reason) => live.foreach(_.reject(reason))
          case Right(vectors) =>
            require(vectors.size == texts.size, "an encoder pass must produce one vector per text")
            complete(live, vectors)
      }
      catch
        case fatal if fatalOf(fatal) => throw fatal
        case NonFatal(e) if live.size > 1 =>
          Console.err.println(s"Packed encoder pass failed: $e. Retrying live requests individually.")
          retry(live, embed)
        case EmbeddingLimits.Exceeded(reason) => live.head.reject(reason)
        case NonFatal(e) => live.head.fail(e)

  @scala.annotation.tailrec
  private def retry(rest: Seq[Command.Encode], embed: Embed): Unit =
    val next = pending(rest)
    if next.nonEmpty then
      deliver(Seq(next.head), embed)
      retry(next.tail, embed)

  private def complete(live: Seq[Command.Encode], vectors: Seq[Embedding]): Unit =
    if live.sizeIs == 1 then
      val request = live.head
      request.releaseEmbedding()
      if !request.cancelled then request.reply.complete(Right(vectors)): Unit
    else
      live.foldLeft(0) { (start, request) =>
        val end = start + request.texts.size
        if !request.cancelled then
          request.releaseEmbedding()
          request.reply.complete(Right(vectors.slice(start, end))): Unit
        end
      }: Unit
