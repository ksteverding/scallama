package scallama

import java.util.concurrent.atomic.{AtomicReference, LongAdder}
import scallama.backend.Backend
import scallama.cuda.CudaError
import scallama.model.TextEncoder

/** Only the model thread retires a backend or opens the replacement. Readers of
  * stats see the device withdrawn before the first attempt to release a resource.
  */
private[scallama] final class EncoderService(first: TextEncoder, processor: () => TextEncoder, context: Int, release: () => Unit,
    onUnavailable: () => Unit = () => (), stable: Boolean = false):
  private enum State:
    case Device
    case Retiring(reason: String)
    case Processor(reason: String, encoder: TextEncoder)
    case Unavailable(rejection: Rejection)
  private val state = AtomicReference[State](State.Device)
  private val onCpu = LongAdder()
  def deviceFault: Option[String] = state.get() match
    case State.Device => None
    case State.Retiring(why) => Some(why)
    case State.Processor(why, _) => Some(why)
    case State.Unavailable(r) => Some(r.message)
  def available: Option[Backend] = state.get() match
    case State.Device => Some(first.backend)
    case State.Processor(_, cpu) => Some(cpu.backend)
    case _ => None
  def name = available.fold("unavailable")(_.name)
  def refusal: Option[Rejection] = state.get() match
    case State.Unavailable(r) => Some(r)
    case _ => None
  def cpuFallbacks: Long = first.cpuFallbacks + onCpu.sum()

  def retire(error: CudaError): Unit =
    val why = s"CUDA encoder disabled: ${error.getMessage}. Restart the process to use CUDA again."
    if state.compareAndSet(State.Device, State.Retiring(why)) then
      scala.util.Try(release()).toEither.left.foreach(e => Console.err.println(s"$why CUDA cleanup failed: $e"))
      scala.util.Try(processor()).toEither match
        case Right(cpu) =>
          state.set(State.Processor(why, cpu))
          Console.err.println(s"$why Using the processor for embeddings.")
        case Left(error) =>
          val failed = Rejection.DeviceFailed(s"$why Processor fallback failed: ${error.getMessage}")
          state.set(State.Unavailable(failed))
          Console.err.println(failed.message)
          onUnavailable()

  def embed(texts: Seq[Array[Int]]): Either[Rejection, Seq[Embedding]] =
    def serve(): Either[Rejection, Seq[Embedding]] = state.get() match
      case State.Device => Right(first.embed(texts, context, stable))
      case State.Processor(_, cpu) =>
        EmbeddingCancellation.check()
        val vectors = cpu.embed(texts, context, stable)
        onCpu.add(vectors.size.toLong)
        Right(vectors)
      case State.Unavailable(failed) => Left(failed)
      case State.Retiring(why) => Left(Rejection.DeviceFailed(why))
    if state.get() == State.Device then CudaError.faultOf(first.backend).foreach(retire)
    try serve()
    catch case CudaError.Terminal(e) if state.get() == State.Device =>
      retire(e)
      serve()
