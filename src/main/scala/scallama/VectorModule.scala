package scallama

import java.lang.ModuleLayer
import java.lang.module.ModuleFinder
import java.nio.file.{Files, Path}
import scala.util.Try

/** The JVM's vector module, and when a load computes with it.
  *
  * The processor's kernels for a dense split and for experts kept in host memory are written
  * against `jdk.incubator.vector`. So are the reference backend's dense products for GPT-OSS
  * and its expert kernel. A JVM started with an incubator module does not use its
  * ahead-of-time cache, and that cache is a fifth of a fresh small model's speed. So
  * `bin/scallama` passes the module only to a run that computes on the processor. The engine
  * checks this requirement after sizing and before it reads weights. With the module absent it
  * raises [[Requirement]], and the command's entry point keeps a record of that load and exits
  * with [[RestartStatus]]. The launcher starts the same command once more with the module. A
  * fresh record lets the next engine start with the module.
  *
  * Ordinary float products also have a scalar implementation. For a CPU server, chat or
  * benchmark, the launcher prefers vectors when they are available. A server that discovers it
  * will run on the CPU can retry at device selection without marking the module as required for
  * the model.
  *
  * The engine raises a requirement before a load needs the module's classes. So a lookup that
  * reads the processor's vector species (a history key, a boundary or partner record) must come
  * after the check. The process exits only at [[atBoundary]], where a launcher can be told to
  * start again.
  */
object VectorModule:
  /** Where a load's arithmetic runs, as far as this module is concerned. */
  enum ComputePlace:
    /** Every layer on the card: the processor's kernels are not touched. */
    case Card
    /** A dense split, which keeps its first layers on the processor. */
    case ProcessorLayers
    /** A mixture of experts whose pool is partly in host memory. */
    case HostExperts
    /** The reference backend on the processor. Its dense products exist for `products`
      * (GPT-OSS), and its expert kernel serves a model with `experts`.
      */
    case Processor(products: Boolean, experts: Boolean)

  /** What a load does when the module is absent. */
  enum MissingAction:
    /** Nothing: the module is here, or this load does not need it. */
    case Nothing
    /** The launcher keeps the record and starts the command again with the module. */
    case Again
    /** No launcher will start it again: the load stops with the option that adds the module. */
    case Refused

  val Module = "jdk.incubator.vector"

  /** The status of a run that asks its launcher for the module; `bin/scallama` restarts on it. */
  val RestartStatus = 75

  def present: Boolean = ModuleLayer.boot().findModule(Module).isPresent

  /** Whether a load at `place` requires the vector module. */
  def computes(place: ComputePlace): Boolean = place match
    case ComputePlace.Card                                => false
    case ComputePlace.ProcessorLayers | ComputePlace.HostExperts => true
    case ComputePlace.Processor(products, experts)        => products || experts

  /** Whether the module must be in the JVM: the load computes with it, or `SCALLAMA_VECTOR=1`
    * asks for it. `SCALLAMA_VECTOR=0` does not remove a requirement from a load that needs the
    * module. It forbids adding the module, and [[act]] then refuses.
    */
  def needed(place: ComputePlace, asked: Option[Boolean] = None): Boolean =
    asked.contains(true) || computes(place)

  /** What a load at `place` does. `asked` is `SCALLAMA_VECTOR`, and `launcher` is
    * `SCALLAMA_LAUNCHER`. The launcher may start the load again only when the module is not
    * forbidden.
    */
  def act(place: ComputePlace, asked: Option[Boolean], present: Boolean, launcher: Boolean): MissingAction =
    if !needed(place, asked) || present then MissingAction.Nothing
    else if launcher && !asked.contains(false) then MissingAction.Again
    else MissingAction.Refused

  /** A requirement from a load that reached the processor's kernels without the module. [[again]]
    * says that the launcher named by `SCALLAMA_LAUNCHER` can start the command once more. The
    * message always names the JVM option, so a live engine that catches the requirement can tell
    * a caller how to start a JVM that has the module.
    */
  final case class Requirement(subject: String, again: Boolean) extends RuntimeException(
    s"$subject: the processor's kernels need the JVM's vector module; start the JVM with --add-modules=$Module",
  )

  /** Called when a load has decided that it computes on the processor, before it reads a weight.
    * With the module absent and a launcher that can start again, it raises [[Requirement]].
    * Otherwise the requirement carries the option that adds the module. It never ends the
    * process and keeps no record itself: [[atBoundary]] does both. A request in a live engine
    * that catches the requirement has neither a retry to tell nor a record to keep.
    */
  def demand(place: ComputePlace, subject: String): Unit =
    act(place, asked, present, launcher) match
      case MissingAction.Nothing => ()
      case MissingAction.Again   => throw Requirement(subject, again = true)
      case MissingAction.Refused => throw Requirement(subject, again = false)

  // A server may land on the CPU after an automatic device choice. Offer the faster path only
  // to a launcher with the module, before listening. A one-shot command for this model can
  // still use its JVM cache.
  private[scallama] final class CpuServer private[VectorModule] () extends RuntimeException(
    "Starting the CPU server again with the JVM vector module")

  private[scallama] def cpuServer(): Unit =
    if serving && asked.isEmpty && !present && ModuleFinder.ofSystem().find(Module).isPresent then
      throw CpuServer()

  /** The process boundary: the one place that turns a requirement into an exit status and keeps
    * the record that the next start reads. A launcher that may start the command again gets
    * [[RestartStatus]]. Every other caller gets the message and a usage error. A requirement
    * raised inside a live engine is caught there, before it reaches this, and becomes a failed
    * request or load. No retry follows it, so it keeps no record.
    */
  def atBoundary[A](body: => A): A =
    try body
    catch
      case retry: CpuServer =>
        retry.getSuppressed.headOption match
          case Some(problem) =>
            Console.err.println(s"Could not release the first load before restarting the CPU server. ${Messages.text(problem)}")
            sys.exit(2)
          case None =>
            Console.err.println(retry.getMessage)
            sys.exit(RestartStatus)
      case requirement: Requirement =>
        val again = requirement.again && launcher && !asked.contains(false)
        if again then keep(s"${requirement.subject} computed on the processor and needed the JVM's vector module\n")
        Console.err.println(requirement.getMessage + (if again then "; starting again with it" else ""))
        sys.exit(if again then RestartStatus else 2)

  /** `SCALLAMA_VECTOR` as the launcher reads it: `1` asks for the module, `0` forbids it. */
  private def asked: Option[Boolean] = sys.env.get("SCALLAMA_VECTOR") match
    case Some("1") => Some(true)
    case Some("0") => Some(false)
    case _         => None

  private def serving: Boolean = sys.env.get("SCALLAMA_LAUNCHER").contains("serve")
  private[scallama] def launcher: Boolean = serving || sys.env.get("SCALLAMA_LAUNCHER").contains("1")

  /** Write a hint for this load into the record file that the launcher named. */
  private def keep(text: String): Unit =
    sys.env.get("SCALLAMA_VECTOR_RECORD").filter(_.nonEmpty).map(Path.of(_)).foreach { at =>
      Try {
        Option(at.getParent).foreach(directory => Files.createDirectories(directory))
        Files.writeString(at, text)
      }.fold(_ => (), _ => ())
    }
