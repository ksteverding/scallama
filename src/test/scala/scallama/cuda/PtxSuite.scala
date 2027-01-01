package scallama.cuda

import scallama.{CardSuite, SoftCard}

import scala.util.Try

/** A suite that reads what NVIDIA's compiler makes of the kernels. That takes no card, but the toolkit: the software card compiles to something else. */
trait PtxSuite extends CardSuite:
  /** The compute capabilities that the installed compiler has, as it numbers them. */
  protected def compilerTargets: Seq[Int] =
    assume(!SoftCard.present, SoftCard.Reason)
    val available = Try(Nvrtc.supportedArchs).toOption
    assume(available.isDefined, "requires NVRTC")
    available.get.getOrElse(Seq(52, 61, 75, 80))
