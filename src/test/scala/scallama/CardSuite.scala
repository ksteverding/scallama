package scallama

import scallama.cuda.DealtTrials

import scala.concurrent.duration.Duration

/** A suite with tests that need a card. The software card takes minutes for what a real one does in seconds, and a kernel
  * that nothing has compiled before takes longer still: a limit that is made for a real card would say nothing there.
  */
trait CardSuite extends munit.FunSuite:
  /** How long a test may take on a real card. */
  def cardLimit: Duration = Duration(30, "s")
  final override def munitTimeout: Duration = if SoftCard.present then Duration(1, "h") else cardLimit

  /** Whether the tests are about the timing itself. No way is faster than another on the software card: what an engine timed
    * there would be chance, and two engines that chose differently round differently. So the first way is taken otherwise.
    */
  def byTheClock: Boolean = false
  override def munitTestTransforms: List[TestTransform] =
    def untimed(test: Test) = test.withBody(() => DealtTrials.first(test.body()))
    super.munitTestTransforms ++ Option.when(SoftCard.present && !byTheClock)(TestTransform("the first way is taken", untimed))
