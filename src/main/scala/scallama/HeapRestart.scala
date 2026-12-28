package scallama

import java.nio.file.{Files, Path}
import scala.util.Try

/** The JVM heap a load needs and the one restart that can give it a larger heap. */
object HeapRestart:
  private inline val GiB = 1L << 30

  /** The heap in whole GiB, with a quarter extra left for garbage collection. Whole GiB are
    * counted first so the addition cannot overflow.
    */
  private[scallama] def gib(need: Long): Long = need / GiB + Math.ceilDiv(need % GiB + need / 4, GiB)

  enum Decision:
    case Fits
    case Restart(heapBytes: Long)
    case Refuse

  final case class Requirement(heapBytes: Long, message: String, refusal: String) extends RuntimeException(message)

  /** Whether a load whose live heap need is `need` bytes fits within `limit`. `hostFree` is
    * the host's available memory, and `mapped` is the mapped processor weights that share it.
    * `setByUser` says whether `SCALLAMA_HEAP` set the limit. `restarted` says whether a
    * restart already happened, or no launcher can make one. The heap asked for adds a quarter
    * for garbage collection and rounds up to whole GiB. Together with `mapped`, it never
    * takes more than three quarters of the available host memory.
    */
  def decide(need: Long, limit: Long, hostFree: Option[Long], setByUser: Boolean, restarted: Boolean, mapped: Long = 0L): Decision =
    if need <= limit then Decision.Fits
    else if setByUser || restarted then Decision.Refuse
    else
      val units = gib(need)
      if hostFree.exists(free => units <= (free - Math.ceilDiv(free, 4L) - mapped) / GiB) then Decision.Restart(units * GiB)
      else Decision.Refuse

  def asked: Boolean = sys.env.get("SCALLAMA_HEAP").exists(_.nonEmpty)

  /** Whether the launcher started this process with the heap an earlier one asked for. */
  def restarted: Boolean = sys.props.contains("scallama.heap.restarted")

  /** Whether a launcher can start this command again: it started this process, has not
    * restarted it yet, and the vector module is not forbidden (the restart carries it).
    */
  def restartable: Boolean =
    VectorModule.launcher && sys.env.get("SCALLAMA_VECTOR_RECORD").exists(_.nonEmpty) &&
      !sys.env.get("SCALLAMA_VECTOR").contains("0")

  def demand(need: Long, limit: Long, hostFree: Option[Long], message: => String, refusal: => String, mapped: Long = 0L): Unit =
    decide(need, limit, hostFree, asked, !restartable, mapped) match
      case Decision.Restart(bytes) => throw Requirement(bytes, message, refusal)
      case _ => ()

  def atBoundary[A](body: => A): A =
    try body
    catch case req: Requirement =>
      if keep(req.heapBytes) then
        Console.err.println(s"${req.getMessage}; starting again with a larger heap")
        sys.exit(VectorModule.RestartStatus)
      else
        Console.err.println(req.refusal)
        sys.exit(2)

  private def keep(heapBytes: Long): Boolean =
    sys.env.get("SCALLAMA_VECTOR_RECORD").filter(_.nonEmpty).exists { at =>
      Try {
        val file = Path.of(at + ".heap")
        Option(file.getParent).foreach(Files.createDirectories(_))
        Files.writeString(file, s"${heapBytes / GiB}g")
      }.isSuccess
    }
