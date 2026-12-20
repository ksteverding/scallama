package scallama

/** The rule by which a way of computing is held against what stands at work: by `scallama
  * tune`, over stretches of tokens counted while requests generate, and by the engine itself,
  * over blocks of its own passes (`cuda/Comparing`).
  *
  * A card at work drifts, and what one measures twice of the same way differs. So a way is
  * taken only if it is ahead of what stands by more than two neighbouring measurements of
  * what stands differed by, and by at least `Margin`: on qwen3:0.6b on an RTX A4000
  * stretches of what stands differed by up to 16% with two requests and 2.7% with three,
  * and a margin of 1% alone took what was not faster.
  */
object Comparison:
  /** The least by which a way has to be ahead of what stands to be taken, where its
    * measurements differ by less (`threshold`).
    */
  val Margin = 0.01

  /** How far apart two neighbouring measurements of what stands were at most, as a ratio
    * less one; 0 from fewer than two. Rates and times alike: the ratio of the larger to the
    * smaller is the same for both.
    */
  def scatter(stood: Seq[Double]): Double =
    stood.sliding(2).collect { case Seq(a, b) => Math.max(a, b) / Math.min(a, b) - 1 }.maxOption.getOrElse(0.0)

  /** By how much a way has to be ahead of what stands to be taken, after these runs of
    * measurements of what stands: `Margin`, or the most that two neighbouring measurements
    * of one run differed by, where that is more. Two runs are not compared with each other:
    * what stands may change between them.
    */
  def threshold(runs: Seq[Seq[Double]]): Double = (Margin +: runs.map(scatter)).max
