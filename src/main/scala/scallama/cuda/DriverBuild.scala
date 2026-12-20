package scallama.cuda

import java.nio.file.{Files, Path}
import scala.util.Try

/** The NVIDIA driver's own build, such as 580.196.07. Drivers of one CUDA version give the same
  * version through the driver API, so what is kept of measurements names the build as well.
  * Linux says it in `/proc/driver/nvidia/version`; nothing where that cannot be read.
  */
private[cuda] object DriverBuild:
  lazy val current: Option[String] = Try(Files.readString(Path.of("/proc/driver/nvidia/version"))).toOption.flatMap(of)

  /** The build in the first line of that file, of the proprietary or the open kernel module. */
  def of(text: String): Option[String] =
    """Kernel Module(?: for \S+)?\s+(\d+(?:\.\d+)+)""".r.findFirstMatchIn(text).map(_.group(1))
