package scallama

import java.lang.management.ManagementFactory
import java.nio.file.{Files, Path}
import jdk.incubator.vector.FloatVector
import scala.annotation.static
import scala.util.Try

/** The product of two numbers plus a third, computed as fast as the processor allows.
  *
  * Where the processor has a fused multiply-add (Intel since Haswell, AMD since Piledriver,
  * every 64-bit ARM processor), this is `Math.fma`: one instruction and one rounding. Where it
  * has none, the JDK computes `Math.fma` exactly in software. That took about 600 times as
  * long as `a * b + c` on a Sandy Bridge Xeon, and `FloatVector.fma` falls back the same way.
  * There it multiplies, then adds; the result can differ in the last bit. The choice is made
  * once, and `Fused` is a static final field, so that the compiled code keeps one branch.
  */
final class MulAdd private ()

object MulAdd:
  /** Whether the JVM computes a fused multiply-add in hardware on this processor. */
  @static val Fused: Boolean = fused(sys.props("os.arch"), Try(Files.readString(Path.of("/proc/cpuinfo"))).toOption,
    Try(ManagementFactory.getPlatformMXBean(classOf[com.sun.management.HotSpotDiagnosticMXBean])
      .getVMOption("UseFMA").getValue.toBoolean).toOption)

  inline def apply(a: Float, b: Float, c: Float): Float = if Fused then Math.fma(a, b, c) else a * b + c

  inline def apply(a: Double, b: Double, c: Double): Double = if Fused then Math.fma(a, b, c) else a * b + c

  /** On x86-64, the `flags` line of `/proc/cpuinfo` names `fma`; every aarch64 processor has it.
    * A HotSpot JVM says whether it uses it (`-XX:-UseFMA` turns it off). Anything not known
    * counts as present: the fused operation is exact everywhere and is only slow without it.
    */
  private[scallama] def fused(arch: String, cpuinfo: Option[String], jvm: Option[Boolean]): Boolean =
    jvm.getOrElse(true) && (arch match
      case "amd64" | "x86_64" => cpuinfo.flatMap(flags).forall(_.contains("fma"))
      case _ => true)

  private def flags(cpuinfo: String): Option[Set[String]] =
    cpuinfo.linesIterator.find(_.takeWhile(_ != ':').trim == "flags").map(_.dropWhile(_ != ':').drop(1).trim.split("\\s+").toSet)

/** `MulAdd` for vectors. It is an object of its own so that the scalar form does not need the
  * vector module (`VectorModule`).
  */
object MulAddLanes:
  inline def apply(a: FloatVector, b: FloatVector, c: FloatVector): FloatVector =
    if MulAdd.Fused then a.fma(b, c) else a.mul(b).add(c)
