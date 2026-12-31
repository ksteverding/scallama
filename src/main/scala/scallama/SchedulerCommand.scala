package scallama

import scallama.backend.MemoryFault
import scallama.decision.Ask
import scallama.model.{ContextOverflow, Input, LensPlan, LensReading, Pooling, SourceId}
import java.util.concurrent.CompletableFuture

/** What the engine thread is asked to do. */
private enum Command:
  case Reserved(lease: QueueLease)
  case Generate(job: Job)
  case Probe(prompt: Encoded, k: Int, reply: CompletableFuture[Either[Rejection, Seq[(Int, Double)]]])
  case Encode(texts: Seq[Array[Int]], reply: CompletableFuture[Either[Rejection, Seq[Embedding]]], enqueued: Long = EncoderTiming.start, disconnected: () => Boolean = () => false, scope: Option[WorkScope] = WorkScope.current, claim: OutputClaim = OutputClaim())
  case Embed(tokens: Array[Input], pooling: Pooling, reply: CompletableFuture[Either[Rejection, Embedding]], disconnected: () => Boolean = () => false, scope: Option[WorkScope] = WorkScope.current, claim: OutputClaim = OutputClaim())
  /** The logit lens or a Jacobian lens over a prompt. */
  case Lens(plan: LensPlan, reply: CompletableFuture[Either[Rejection, LensReading]], salt: String, scope: Option[WorkScope] = WorkScope.current)
  /** Questions to a decision model; the reply has the scores of each question's options. */
  case Decide(asks: Seq[Ask], sources: Seq[(SourceId, Prepared)], reply: CompletableFuture[Either[Rejection, Seq[Seq[Double]]]], scope: Option[WorkScope] = WorkScope.current)
  /** Work on the engine thread between passes, without taking a sequence slot. */
  case BetweenPasses(run: () => Unit, reply: CompletableFuture[Either[Rejection, Unit]])
  /** Wakes the worker because a sticky device fault was recorded. */
  case Fault
  case Shutdown

  def pending: Option[Command] = this match
    case Reserved(lease) => lease.pending
    case other           => Some(other)

  def beforeAcquisition: Option[Command] = this match
    case Reserved(lease) => lease.beforeAcquisition
    case other           => Some(other)

  def activate(): Boolean = this match
    case Reserved(lease) => lease.activate()
    case _               => true

  def holdOutput(): Unit = this match
    case c: Encode => c.claim.hold()
    case c: Embed  => c.claim.hold()
    case other     => other.generating.foreach(_.holdOutput())

  def releaseEmbedding(): Unit = this match
    case c: Encode => c.claim.release()
    case c: Embed  => c.claim.release()
    case _         => ()

  def cancelled: Boolean = this match
    case Reserved(lease) => lease.pending.forall(_.cancelled)
    case Generate(job) => job.cancelled
    case Probe(_, _, reply) => reply.isCancelled
    case c: Encode => c.reply.isCancelled || (c.disconnected() && c.reply.cancel(false))
    case c: Embed => c.reply.isCancelled || (c.disconnected() && c.reply.cancel(false))
    case c: Lens       => c.reply.isCancelled || c.scope.exists(_.cancelled)
    case Decide(_, _, reply, scope) => reply.isCancelled || scope.exists(_.cancelled)
    case _             => false

  /** The model admitted this work, or a pass for it ended (`WorkScope.progressed`). */
  def progressed(): Unit = this match
    case Generate(job) => job.progressed()
    case c: Encode     => c.scope.foreach(_.progressed())
    case c: Embed      => c.scope.foreach(_.progressed())
    case c: Lens       => c.scope.foreach(_.progressed())
    case c: Decide     => c.scope.foreach(_.progressed())
    case _             => ()

  def abandonIfCancelled(): Boolean =
    val stopped = cancelled
    if stopped then abandon(Rejection.Closed)
    stopped

  def hasMedia: Boolean = this match
    case Generate(job)       => job.prompt.sources.nonEmpty
    case Probe(prompt, _, _) => prompt.sources.nonEmpty
    case _                   => false

  def withProbeCancellation[A](work: => A): A = this match
    case Probe(_, _, reply) => EmbeddingCancellation.during(() => reply.isCancelled)(work)
    case _: Lens            => EmbeddingCancellation.during(() => cancelled, () => progressed())(work)
    case _                  => work

  /** The text-generation request, if this command is one. */
  def generating: Option[Job] = this match
    case Generate(job) => Some(job)
    case _             => None

  /** Whether this continues from what a slot holds of its prompt; the others read from the first position. */
  def continues: Boolean = this match
    case Generate(_) | Probe(_, _, _) => true
    case _                            => false

  /** Whether this asks for an answer in speech. */
  def aloud: Boolean = this match
    case Reserved(lease) => lease.pending.exists(_.aloud)
    case Generate(job) => job.aloud.isDefined
    case _             => false

  /** Whether the requests that are generating get a step before the next command starts. So
    * several lens readings in a row do not hold them up together.
    */
  def yieldsStep: Boolean = this match
    case _: Lens => true
    case _       => false

  private def sources = this match
    case Generate(job)         => job.prompt.sources
    case Probe(prompt, _, _)   => prompt.sources
    case Decide(_, rows, _, _) => rows
    case _                     => Nil

  lazy val sourceKeys: Map[SourceId, String] = sources.iterator.map((id, prepared) => id -> prepared.key).toMap

  /** The sources that are a video's frames: pictures of two frames. */
  lazy val videoSources: Set[SourceId] = sources.iterator.collect { case (id, Prepared.Picture(image, _)) if image.later.isDefined => id }.toSet

  lazy val inputs: Array[Input] = this match
    case Generate(job)      => job.prompt.inputs
    case Probe(prompt, _, _) => prompt.inputs
    case Embed(tokens, _, _, _, _, _) => tokens
    case c: Lens => c.plan.inputs
    case Decide(asks, _, _, _)  => asks.maxByOption(_.length).fold(Array.empty[Input])(_.inputs)
    case BetweenPasses(_, _) | Encode(_, _, _, _, _, _) | Fault => Array.empty
    case Reserved(_) | Shutdown => Array.empty

  /** Completes the caller's future, if this command has one. */
  private def withReply(finish: [A] => CompletableFuture[Either[Rejection, A]] => Unit): Unit = this match
    case Probe(_, _, reply) => finish(reply)
    case Encode(_, reply, _, _, _, _) => finish(reply)
    case Embed(_, _, reply, _, _, _) => finish(reply)
    case c: Lens => finish(c.reply)
    case Decide(_, _, reply, _) => finish(reply)
    case BetweenPasses(_, reply) => finish(reply)
    case Reserved(_) | Generate(_) | Fault | Shutdown => ()

  /** Ends the command without writing anything more: the worker is going away. */
  def abandon(reason: Rejection): Unit = this match
    case Reserved(lease) => lease.abandon(reason)
    case Generate(job)   => job.abandon(reason)
    case _               =>
      releaseEmbedding()
      withReply([A] => (reply: CompletableFuture[Either[Rejection, A]]) => reply.complete(Left(reason)): Unit)

  def reject(reason: Rejection): Unit = this match
    case Reserved(lease) => lease.abandon(reason)
    case Generate(job)   => job.reject(reason)
    case _               =>
      releaseEmbedding()
      withReply([A] => (reply: CompletableFuture[Either[Rejection, A]]) => reply.complete(Left(reason)): Unit)

  /** Rewinding a slot can need a new cache or index. Single-pass requests also take their pages here. */
  def failedStart(error: Throwable, context: Int): Unit = error match
    case full: ContextOverflow => reject(Command.refusal(full, context))
    case e if MemoryFault.allocationFailed(e) => reject(Rejection.NoCapacity(Messages.text(e)))
    case _ => fail(error)

  /** Rejects a prompt that exceeds the context or the device capacity while its inputs are
    * prepared. Passes other failures on to the waiting caller.
    */
  def fail(error: Throwable): Unit = error match
    case shortage: SourceRows.DeviceShortage => reject(shortage.reason)
    case ContextOverflow(needed, available) => reject(Rejection.ContextOverflow(needed, available))
    case _ => this match
      case Reserved(lease) => lease.pending.foreach(_.fail(error))
      case Generate(job)   => job.fail(error)
      case _               =>
        releaseEmbedding()
        withReply([A] => (reply: CompletableFuture[Either[Rejection, A]]) => reply.completeExceptionally(error): Unit)

private object Command:
  /** A slot can run out of memory even while preparing to read the first input. */
  def refusal(full: ContextOverflow, context: Int): Rejection =
    if full.available < context then Rejection.NoCapacity(s"no memory for a cache of ${full.needed} positions")
    else Rejection.ContextOverflow(full.needed, full.available)
