package scallama.cuda

/** CUDA major and minor, as NVRTC and the driver report them. */
final case class CudaVersion(major: Int, minor: Int):
  override def toString: String = s"$major.$minor"

/** An NVRTC library that loaded: what it is, its version and the targets it
  * lists (`None` where it cannot say).
  */
final case class Compiler[A](library: A, version: CudaVersion, targets: Option[Seq[Int]])

/** The compiler that fits a card and driver, and the target it compiles for. */
final case class Fit[A](compiler: Compiler[A], target: CompileTarget)

/** Which installed NVRTC compiles the kernels. Two things decide, and loading is neither: the
  * compiler has a target for the card (`CompileTarget.choose`), and the driver loads what it
  * makes, which it does for a compiler of its own major CUDA version or an older one. A driver
  * of CUDA 12.8 rejects the PTX of CUDA 13; one of CUDA 13.0 (580.196.07, RTX A4000) loads the
  * PTX 9.1 of NVRTC 13.1. So a CUDA 13 found first serves neither a Pascal card, for which it
  * has no target, nor a driver of CUDA 12; a CUDA 12 beside it does. Among the compilers that
  * fit, the first with the card's own target is taken, else the first.
  */
object CompilerChoice:
  def pick[A](compilers: Seq[Compiler[A]], card: (Int, Int), driver: CudaVersion): Either[String, Fit[A]] =
    val judged  = compilers.map(c => c -> fits(c, card, driver))
    val fitting = judged.collect { case (c, Right(target)) => Fit(c, target) }
    fitting.find(_.target.ownedBy(card)).orElse(fitting.headOption).toRight {
      val reasons = judged.collect { case (c, Left(why)) => s"${c.library} (NVRTC ${c.version}): $why" }
      s"no CUDA compiler (NVRTC) fits this card and driver:\n  ${reasons.mkString("\n  ")}\n" +
        "A CUDA toolkit that has a target for the card and is of the driver's major CUDA version or older is needed (CUDA_HOME names its directory)."
    }

  private def fits[A](c: Compiler[A], card: (Int, Int), driver: CudaVersion): Either[String, CompileTarget] =
    CompileTarget.choose(card, c.targets).flatMap { target =>
      if c.version.major <= driver.major then Right(target)
      else Left(s"it is of CUDA ${c.version.major}, newer than the driver's CUDA $driver, which does not load its code")
    }
