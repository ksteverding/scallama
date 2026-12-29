package scallama

/** The rule for comparing a way of computing with the current variant while serving. `scallama
  * tune` uses it over timed runs of tokens counted while requests generate, and the engine
  * itself uses it over blocks of its own passes (`cuda/Comparing`).
  *
  * A card under load drifts, and two measurements of the same variant differ. So a variant is
  * taken only if it is faster than the current variant by more than two neighbouring
  * measurements of the current variant differed by, and by at least `Margin`. On qwen3:0.6b on
  * an RTX A4000, timed runs of the current variant differed by up to 16% with two requests and
  * 2.7% with three, and a margin of 1% alone accepted variants that were not faster.
  */
object Comparison:
  /** The least by which a variant must be faster than the current variant to be taken, when
    * the measurements of the current variant differ by less than that (`threshold`).
    */
  val Margin = 0.01

  /** How far apart two neighbouring measurements of the current variant were at most, as
    * a ratio minus one. It is 0 with fewer than two measurements. Rates and times alike:
    * the ratio of the larger to the smaller is the same for both.
    */
  def scatter(stood: Seq[Double]): Double =
    stood.sliding(2).collect { case Seq(a, b) => Math.max(a, b) / Math.min(a, b) - 1 }.maxOption.getOrElse(0.0)

  /** Two pairs in each order. Under linear drift both medians refer to the same time. */
  private[scallama] def middleFour(times: Seq[Long]): Long =
    val sorted = times.sorted
    sorted(1) + (sorted(2) - sorted(1)) / 2

  /** Reject large changes even when the other route seems faster. */
  private[scallama] def unstable(times: Seq[Double]): Boolean = times.exists(t => !t.isFinite || t <= 0) || scatter(times) > 0.20

  private[scallama] def disturbedPair(a: Double, b: Double, c: Double, d: Double): Boolean =
    unstable(Seq(a, d)) || unstable(Seq(b, c))

  /** How much faster than the current variant a variant must be to be taken, given these
    * runs of measurements of the current variant: `Margin`, or the largest difference
    * between two neighbouring measurements in one run, if that is more. Two runs are not
    * compared with each other: the current variant may change between them.
    */
  def threshold(runs: Seq[Seq[Double]]): Double = (Margin +: runs.map(scatter)).max
