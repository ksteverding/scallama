package scallama

import java.util.concurrent.BlockingQueue
import scala.collection.mutable
import scala.util.control.NonFatal
import scallama.backend.{Backend, CpuBackend, Preparing}
import scallama.cuda.{CudaDevices, CudaError}
import scallama.gguf.GgufFile
import scallama.model.{ModelConfig, TextEncoder}
import scallama.tokenizer.Tokenizer

/** Whole texts use the engine's FIFO queue and model thread. Adjacent ready requests may
  * share one packed pass, up to the configured parallelism. Queries and shutdown remain
  * barriers in the queue.
  */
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

  private def prepare(encoder: TextEncoder, config: ModelConfig, tokenizer: Tokenizer, context: Int, options: EngineOptions): Unit =
    val report = options.preparing
    optional("product trials")(report.during(Preparing.Step.Trials)(encoder.calibrate(options.measuring)))
    val limit = context.min(16)
    optional("warm-up")(report.during(Preparing.Step.EncoderWarmup, Some(config.layers.toLong)) {
      val ids = EmbeddingRequests.tokens(tokenizer, Seq("The red book was on the bench by the lake when we left."), limit, limit, truncate = true)
      ids.foreach(texts => encoder.warmup(texts.head, report))
    })

  def serve(backend: Backend, file: GgufFile, config: ModelConfig, tokenizer: Tokenizer, context: Int,
      options: EngineOptions, inbox: BlockingQueue[Command], release: () => Unit, onUnavailable: () => Unit = () => ())(ready: (EncoderService, Seq[String]) => Unit): Unit = scala.util.Using.Manager { use =>
    val first = options.preparing.during(Preparing.Step.Weights)(TextEncoder(backend, file, config))
    val service = EncoderService(first, () => TextEncoder.processor(use(CpuBackend()), file, config), context, release, onUnavailable,
      stable = options.stableBatching)
    try prepare(first, config, tokenizer, context, options)
    catch case CudaError.Terminal(e) => service.retire(e)
    val description = attempt(service.available.toSeq.flatMap(_.describe)).fold({
      case CudaError.Terminal(e) =>
        service.retire(e)
        Seq(e.getMessage)
      case e => Seq(s"Encoder measurements unavailable: ${e.getMessage}")
    }, identity)
    ready(service, service.name +: description)
    val wake = () => {
      inbox.offer(Command.Aside(() => CudaError.faultOf(backend).foreach(service.retire), new java.util.concurrent.CompletableFuture(), false))
      ()
    }
    CudaError.waking(backend, wake)(run(inbox, options.parallel, service.embed, onUnavailable))
  }.get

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

  // Any failure of the worker, fatal ones included, answers every waiting caller before it continues.
  @scala.annotation.nowarn("msg=Catching Throwable")
  def run(inbox: BlockingQueue[Command], parallel: Int, embed: Seq[Array[Int]] => Either[Rejection, Seq[Embedding]], onFatal: () => Unit = () => ()): Unit =
    val inFlight = mutable.Set.empty[Command]
    def guarded(commands: Seq[Command])(work: => Unit): Unit =
      try work
      catch
        case fatal if fatalOf(fatal) =>
          throw fatal
        case NonFatal(error) => commands.foreach(_.fail(error))
      inFlight --= commands

    // Once a pass stops, a cancelled caller need not keep its claim through a retry of the other requests.
    def pending(group: Seq[Command.Encode]): Seq[Command.Encode] =
      val (gone, live) = group.partition(_.cancelled)
      gone.foreach(_.releaseEmbedding())
      live

    def deliver(group: Seq[Command.Encode]): Unit =
      val live = pending(group)
      if live.nonEmpty then
        try EmbeddingCancellation.during(() => live.exists(_.cancelled), () => live.foreach(_.progressed())) {
          val texts = if live.sizeIs == 1 then live.head.texts else live.flatMap(_.texts)
          embed(texts) match
            case Left(reason) => live.foreach(_.reject(reason))
            case Right(vectors) =>
              require(vectors.size == texts.size, "an encoder pass must produce one vector per text")
              if live.sizeIs == 1 then
                live.head.releaseEmbedding()
                if !live.head.cancelled then live.head.reply.complete(Right(vectors)): Unit
              else
                live.foldLeft(0) { (start, c) =>
                  val end = start + c.texts.size
                  if !c.cancelled then
                    c.releaseEmbedding()
                    c.reply.complete(Right(vectors.slice(start, end))): Unit
                  end
                }: Unit
        }
        catch
          case fatal if fatalOf(fatal) => throw fatal
          case NonFatal(e) if live.size > 1 =>
            Console.err.println(s"Packed encoder pass failed: $e. Retrying live requests individually.")
            @scala.annotation.tailrec def retry(rest: Seq[Command.Encode]): Unit =
              val next = pending(rest)
              if next.nonEmpty then
                deliver(Seq(next.head))
                retry(next.tail)
            retry(live)
          case EmbeddingLimits.Exceeded(reason) => live.head.reject(reason)
          case NonFatal(e) => live.head.fail(e)

    def own(command: Command): Command =
      inFlight += command
      command

    try
      Iterator.continually(own(inbox.take())).takeWhile(_ != Command.Shutdown).foreach {
        case first if first.pending.exists { case _: Command.Encode => true; case _ => false } =>
          val group = inbox.synchronized {
            val rest = Iterator.fill(parallel - 1)(Option(inbox.peek())).takeWhile(_.exists(_.pending.exists {
              case _: Command.Encode => true
              case _ => false
            })).map(_ => own(inbox.remove()))
            first +: rest.toVector
          }
          val active = group.flatMap { entry =>
            val member = entry.pending.collect { case c: Command.Encode => c }
            member.foreach(own)
            val started = entry.activate()
            if member.forall(_ ne entry) then inFlight -= entry
            if !started then member.foreach(inFlight -= _)
            member.filter(_ => started)
          }
          try guarded(active) {
            if EncoderTiming.enabled then active.foreach(c => EncoderTiming.elapsed("queue", c.texts.size, c.enqueued))
            deliver(active)
          }
          finally active.foreach(_.releaseEmbedding())
        case command @ Command.BetweenPasses(work, reply, _) =>
          guarded(Seq(command)) {
            work(): Unit
            reply.complete(Right(())): Unit
          }
        case other => guarded(Seq(other))(other.reject(Rejection.Unsupported("the text encoder only serves embeddings")))
      }
    catch case error: Throwable =>
      onFatal()
      inFlight.foreach {
        case Command.BetweenPasses(_, reply, _) => reply.completeExceptionally(error): Unit
        case _ => ()
      }
      throw error
    finally
      inFlight.foreach(_.abandon(Rejection.Closed))
      Iterator.continually(Option(inbox.poll())).takeWhile(_.isDefined).flatten.foreach(_.abandon(Rejection.Closed))
