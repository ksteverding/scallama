package scallama.sampling

import scallama.{argMax, loop, sumOf, topIndices, Top}
import scala.annotation.tailrec
import scala.util.{Random, Sorting}
import scala.util.hashing.byteswap64
import scala.collection.mutable

/** Sampling parameters. A temperature of zero selects the most likely token. */
final case class SamplingParams(
    temperature: Float = 0.6f,
    topK: Int = SamplingParams.DefaultTopK,
    topP: Float = 0.95f,
    seed: Option[Long] = None,
    minP: Float = SamplingParams.DefaultMinP,
)

object SamplingParams:
  // The prediction layer's rehearsal uses the same shortlist as a default request.
  // Its size is chosen, not measured.
  private[scallama] inline val DefaultTopK = 20
  // Zero leaves the minimum probability filter off.
  private[scallama] inline val DefaultMinP = 0
  val Greedy: SamplingParams = SamplingParams(temperature = 0f)

/** The tokens that can be sampled at one step and their probabilities, which sum to one. */
final case class Distribution(tokens: Array[Int], probs: Array[Double]):
  def prob(token: Int): Double =
    val at = tokens.indexOf(token)
    if at >= 0 then probs(at) else 0.0

/** Picks the next token from a logit vector. It applies top-k first, then temperature, then
  * min-p, then nucleus (top-p) over the tokens that min-p leaves.
  */
final class Sampler(params: SamplingParams):
  SamplingRange.of(params.temperature, params.topK, params.topP, params.minP).foreach { range =>
    throw IllegalArgumentException(s"${range.field} must be ${range.requirement}")
  }
  private[scallama] def seeded: Boolean = params.seed.isDefined
  private val rng = Sampler.random(params.seed)

  private val single = params.temperature == 0f || params.topK == 1

  // Even a one-token draw advances the generator. A later speculative check must see
  // the same stream as a draw from the explicit distribution.
  private def one(token: Int): Int =
    rng.nextDouble(): Unit
    token

  def sample(logits: Array[Float]): Int =
    if single then one(Sampler.leader(logits)) else draw(distribution(logits))

  /** Samples in the same way from the largest logits alone. They are at least `few`, or all. */
  def sample(largest: Top): Int =
    if single then
      validate(largest)
      one(largest.indices(0))
    else draw(distribution(largest))

  /** How many of the largest logits a sample depends on, when it is not all of them. Without
    * a temperature it is one; otherwise it is the number that top-k keeps. Min-p only drops
    * tokens from that set, and without top-k every logit is needed. A model can then leave the
    * remaining logits on its device.
    */
  val few: Option[Int] = if params.temperature <= 0f then Some(1) else Option.when(params.topK > 0)(params.topK)

  /** The distribution `sample` draws from. */
  def distribution(logits: Array[Float]): Distribution = distribution(Top.of(logits, width(logits.length)))

  private def width(available: Int): Int = few match
    case Some(k) => k.min(available)
    case None => available

  private def validate(largest: Top): Unit =
    require(largest.values.nonEmpty && largest.values(0).isFinite, "sampling needs a finite leading logit")
    require(largest.complete || few.exists(_ <= largest.values.length), "too few usable logits for sampling")

  /** The same from the largest logits, in descending order: as many as `few` says, or all. */
  def distribution(largest: Top): Distribution =
    validate(largest)
    if single then Distribution(Array(largest.indices(0)), Array(1.0))
    else
      val kept = width(largest.values.length)
      val best = largest.values(0)
      val weights = new Array[Double](kept)
      // Add the smallest weights first, so a long tail of small weights is not lost beside
      // the leading 1.
      val total = sumOf(kept) { j =>
        val i = kept - 1 - j
        val score = largest.values(i)
        require(!java.lang.Float.isNaN(score), "cannot sample a NaN logit")
        val delta = score - best
        // Keep seeded draws the same at ordinary magnitudes while allowing opposite finite extremes.
        val scaled =
          if delta == Float.NegativeInfinity && score.isFinite then (score.toDouble - best) / params.temperature
          else (delta / params.temperature).toDouble
        // The leader weighs 1, so a weight is also the share of the highest probability.
        val w = Math.exp(scaled)
        weights(i) = if w < params.minP then 0.0 else w
        weights(i)
      }
      val cutoff = params.topP * total
      def normalized(n: Int, mass: Double): Distribution =
        val probs = if n == kept then weights else weights.take(n)
        loop(n)(i => probs(i) /= mass)
        Distribution(largest.indices.take(n), probs)

      // A full nucleus includes every positive weight, even when the first few weights
      // already sum to the rounded total.
      @tailrec def nucleus(n: Int, mass: Double): Distribution =
        if n == kept || (n > 0 && mass >= cutoff) then normalized(n, mass)
        else nucleus(n + 1, mass + weights(n))
      if params.topP == 1f then normalized(weights.lastIndexWhere(_ > 0.0) + 1, total)
      else nucleus(0, 0.0)

  def draw(d: Distribution): Int = d.tokens(Sampler.pick(d.probs, rng.nextDouble()))

  /** A uniform random number in [0, 1) from this sampler's generator. */
  def uniform(): Double = rng.nextDouble()

  /** Draws from the part of `p` that exceeds `q`, normalized. This is the correction step of
    * speculative sampling. It falls back to `p` if there is no excess.
    */
  def drawExcess(p: Distribution, q: Distribution): Int =
    // A short support is cheap to scan. When both distributions are wide, index the draft once
    // and accumulate the excess in the target's original draw order.
    val draftMass: Int => Double =
      if Math.min(p.tokens.length, q.tokens.length) <= 64 then q.prob
      else
        val byToken = mutable.LongMap.empty[Double]
        q.tokens.indices.reverseIterator.foreach(i => byToken(q.tokens(i).toLong) = q.probs(i))
        token => byToken.getOrElse(token.toLong, 0.0)
    val excess = p.tokens.lazyZip(p.probs).map((token, prob) => Math.max(0.0, prob - draftMass(token)))
    val total  = excess.sum
    if total <= 0 then draw(p) else p.tokens(Sampler.pick(excess, rng.nextDouble() * total))

object Sampler:
  /** The random numbers of an answer. `Random` makes nearly the same first number from neighbouring seeds,
    * and from small ones none below a half. So the bits of a seed are mixed first.
    */
  private[scallama] def random(seed: Option[Long]): Random = seed.fold(new Random)(seed => new Random(byteswap64(seed)))

  /** The last positive interval takes any remainder from rounding. A tiny excess multiplied by
    * a draw in [0, 1) can round up to the whole excess.
    */
  private def pick(weights: Array[Double], r: Double): Int =
    @tailrec def find(i: Int, remaining: Double): Int =
      if i == weights.length then
        val last = weights.lastIndexWhere(_ > 0.0)
        require(last >= 0, "no positive sampling weight")
        last
      else if remaining < weights(i) then i
      else find(i + 1, remaining - weights(i))
    find(0, r)

  // As in topIndices, a NaN cannot outrank a usable logit.
  private inline def score(x: Float): Float = if java.lang.Float.isNaN(x) then Float.NegativeInfinity else x

  private def leader(logits: Array[Float]): Int =
    // With a finite initial value the strict comparison already skips NaNs.
    val best = if logits.nonEmpty && java.lang.Float.isNaN(logits(0)) then argMax(logits.length)(i => score(logits(i))) else argMax(logits)
    require(best >= 0 && logits(best).isFinite, "sampling needs a finite leading logit")
    best

  // Keep the ordinary loop free of a NaN test on every vocabulary entry.
  private def massOf(logits: Array[Float], start: Int, count: Int, max: Double): Double =
    val mass = sumOf(count)(i => Math.exp(logits(i + start) - max))
    if java.lang.Double.isNaN(mass) then sumOf(count)(i => Math.exp(score(logits(i + start)) - max)) else mass

  private def logSoftmax(logits: Array[Float]): Int => Double =
    val best = leader(logits)
    val max = logits(best).toDouble
    // Sum the other weights on their own. Adding each weight to 1 can lose an entire
    // vocabulary of small contributions when the best token is first.
    val tail = massOf(logits, 0, best, max) + massOf(logits, best + 1, logits.length - best - 1, max)
    val logMass = Math.log1p(tail)
    i => (score(logits(i)) - max) - logMass

  /** Plain full-vocabulary log-probability lookup for a single `logits` array. */
  private[scallama] def logProbOf(logits: Array[Float]): Int => Double = logSoftmax(logits)

  /** Probability of `token` under the plain softmax of `logits`. */
  def probability(logits: Array[Float], token: Int): Double = Math.exp(logSoftmax(logits)(token))

  /** Log-probabilities of the `k` most likely tokens, for diagnostics. */
  def topLogProbs(logits: Array[Float], k: Int): Seq[(Int, Double)] =
    val logProb = logSoftmax(logits)
    topIndices(logits, k).toSeq.map(i => i -> logProb(i))

  /** Log-probabilities of the `k` most likely tokens accepted by `keep`, with each log
    * probability still computed over the whole unmasked vocabulary. Inspects a small top
    * window first so large vocabularies are rarely scanned in full.
    */
  private[scallama] def topLogProbs(logits: Array[Float], k: Int, keep: Int => Boolean): Seq[(Int, Double)] =
    val logProb = logSoftmax(logits)
    if k <= 0 || logits.isEmpty then Nil
    else
      @tailrec def find(window: Int): Seq[Int] =
        val ranked = topIndices(logits, window)
        val kept   = ranked.filter(keep)
        if kept.length >= k || window >= logits.length then kept.take(k).toSeq
        else if window >= logits.length / 4 then
          val allowed = logits.indices.filter(keep).toArray
          Sorting.stableSort(allowed, (a: Int, b: Int) => logits(a) > logits(b) || (logits(b).isNaN && !logits(a).isNaN))
          allowed.take(k).toSeq
        else find((window * 4).min(logits.length))
      find((k * 4).max(32).min(logits.length)).map(i => i -> logProb(i))

  /** Log probability of `chosen` under the plain softmax of all `logits`, and the `k` most
    * likely alternatives. Both are computed once over the same distribution: temperature 1,
    * no top-k and no top-p.
    */
  def tokenLogProb(logits: Array[Float], chosen: Int, k: Int): (Double, Seq[(Int, Double)]) =
    val logProb = logSoftmax(logits)
    val top = if k <= 0 then Seq.empty else topIndices(logits, k).toSeq.map(i => i -> logProb(i))
    (logProb(chosen), top)
