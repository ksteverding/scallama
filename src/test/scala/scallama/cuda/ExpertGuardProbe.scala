package scallama.cuda

import scallama.VectorModule

/** A partial expert pool's guard in a child JVM without the module, for
  * [[scallama.VectorModuleSuite]]: `withHistory` must ask before it evaluates the history
  * thunk, whose key reads the processor's vector species.
  */
object ExpertGuardProbe:
  def main(args: Array[String]): Unit = VectorModule.atBoundary {
    ExpertCache.withHistory(throw AssertionError("the expert history was read before the module check"))(_ => ())
    println("no restart")
  }
