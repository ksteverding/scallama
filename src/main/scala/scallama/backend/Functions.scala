package scallama.backend

import scala.annotation.unroll
import scallama.Sizes

/** The Hadamard transform in Sylvester's order, scaled by the inverse square root of its size.
  * With that scale it is its own inverse.
  */
object Hadamard:
  /** Transforms the `block` values of `x` starting at `at`, in place. `block` must be a power
    * of two.
    */
  def turn(x: Array[Float], at: Int, block: Int): Unit =
    require(block > 0 && Integer.bitCount(block) == 1, s"a Hadamard block of $block")
    scallama.loop(Integer.numberOfTrailingZeros(block)) { stage =>
      val span = 1 << stage
      scallama.loop(block / 2) { pair =>
        // Skip the second half of every completed butterfly group.
        val first = at + pair + (pair & -span)
        val a = x(first)
        val b = x(first + span)
        x(first) = a + b
        x(first + span) = a - b
      }
    }
    val scale = (1.0 / Math.sqrt(block)).toFloat
    scallama.loop(block)(i => x(at + i) *= scale)

/** A nonlinearity, as a function of one value. */
enum Activation:
  /** `x · sigmoid(x)` */
  case Silu

  /** The tanh approximation of GELU. */
  case Gelu

  /** Nothing below zero. */
  case Relu

  /** The value itself: with it, `gated` is a plain product. */
  case Linear

  /** GELU as it is defined, with the error function. */
  case GeluErf

  /** The bounded SwiGLU used by GPT-OSS, including the offset of its linear input. */
  case GptOss

  /** Inkling 2's gate: `beta · tanh(x / beta) · sigmoid(x)`. It is multiplied by a linear
    * input that is bent the same way: `linear · tanh(up / linear)`.
    */
  case Situ(beta: Float, linear: Float)

  def linearInput(up: Float): Float = this match
    case GptOss          => Math.clamp(up, -Activation.GptOssLimit, Activation.GptOssLimit) + 1f
    case Situ(_, linear) => (linear * Math.tanh(up.toDouble / linear)).toFloat
    case _               => up
  def gated(gate: Float, up: Float): Float = apply(gate) * linearInput(up)

  def apply(x: Float): Float =
    val g = x.toDouble
    (this match
      case GptOss =>
        val gate = Math.min(g, Activation.GptOssLimit.toDouble)
        gate / (1.0 + Math.exp(-1.702 * gate))
      case Silu => g / (1.0 + Math.exp(-g))
      case Situ(beta, _) => beta * Math.tanh(g / beta) / (1.0 + Math.exp(-g))
      case Gelu => 0.5 * g * (1.0 + Math.tanh(Activation.GeluCoefficient * (g + 0.044715 * g * g * g)))
      case Relu    => Math.max(g, 0.0)
      case Linear  => g
      case GeluErf => Activation.geluErf(g)
    ).toFloat

object Activation:
  // GPT-OSS clips the gate above and the linear input on both sides before adding its offset.
  private[backend] inline val GptOssLimit = 7f

  /** The activations that take no bounds of a model's own. */
  val values: Array[Activation] = Array(Silu, Gelu, Relu, Linear, GeluErf, GptOss)

  /** sqrt(2 / π) */
  private val GeluCoefficient = 0.7978845608028654

  /** GELU as it is defined, with the error function (to seven digits). */
  def geluErf(x: Double): Double = 0.5 * x * (1.0 + erf(x / Math.sqrt(2.0)))

  /** The error function, to seven digits. */
  def erf(x: Double): Double =
    val t    = 1.0 / (1.0 + 0.3275911 * Math.abs(x))
    val poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    Math.signum(x) * (1.0 - poly * Math.exp(-x * x))

/** One router offset per expert and three bias matrices with one row per expert. */
final case class ExpertBias[W](router: W, gate: W, up: W, down: W):
  def map[A](f: W => A): ExpertBias[A] = ExpertBias(f(router), f(gate), f(up), f(down))

/** Which experts of a mixture-of-experts layer each row uses, and how much each one counts.
  * Both arrays hold `used` entries per row.
  */
final case class Routes(experts: Array[Int], weights: Array[Float])

/** How a router's scores become shares: softmax over the scores, or the sigmoid of each score. */
enum ExpertGating(val code: Int):
  case Softmax extends ExpertGating(1)
  case Sigmoid extends ExpertGating(2)

object ExpertGating:
  /** The gating function a file names by its GGUF number. */
  def parse(code: Int): Option[ExpertGating] = values.find(_.code == code)

/** Where a per-expert selection bias is added when ranking experts: to the sigmoid score
  * (`Score`) or to the router logit before the sigmoid (`Logit`). In both cases the routing
  * weights come from the unbiased sigmoid scores.
  */
enum RouterBiasSpace(val id: String):
  case Score extends RouterBiasSpace("score")
  case Logit extends RouterBiasSpace("logit")

object RouterBiasSpace:
  /** The router bias space a file names in its GGUF metadata. */
  def parse(id: String): Option[RouterBiasSpace] = values.find(_.id == id)

/** How a mixture-of-experts layer turns router scores into shares. It applies `gating` to the
  * scores. Where `normalize` holds, it normalizes the shares to sum to one. Where `scale` is
  * not 1, it multiplies them by `scale`. When a selection bias is supplied with sigmoid gating,
  * `biasSpace` picks whether it is added after or before the sigmoid.
  */
final case class ExpertRouting(
    gating: ExpertGating = ExpertGating.Softmax,
    normalize: Boolean = true,
    scale: Float = 1f,
    biasSpace: RouterBiasSpace = RouterBiasSpace.Score,
)

object ExpertRouting:
  /** The most experts of a layer and the most that a row uses, among which a device chooses
    * (ROUTE_MAX and ROUTE_USED in expert_route.cuh).
    */
  val MostExperts = 1024
  val MostUsed    = 32

object Routing:
  // All the chosen sigmoid shares can round to zero. Keep the denominator positive even then.
  private[scallama] inline val ShareEps = 1e-20

  /** Returns the `used` highest-scoring experts for each of `n` rows of router scores over
    * `count` experts, best first, and their softmax probabilities scaled to sum to one. The
    * lower index wins a tie. NaN ranks as negative infinity. When the best score is infinite,
    * its ties split the full share.
    */
  def select(scores: Array[Float], n: Int, count: Int, used: Int): Routes =
    // A prompt's pass calls this for every row in every layer while the device waits. The
    // rows are filled in place, without a collection for each row.
    val k       = Math.clamp(used, 0, count)
    val experts = new Array[Int](Sizes.elements(n, k))
    val weights = new Array[Float](Sizes.elements(n, k))
    val row     = new Array[Float](count)
    val shares  = new Array[Double](k)
    scallama.loop(n) { t =>
      scallama.loop(count) { i =>
        val score = scores(t * count + i)
        row(i) = if score.isNaN then Float.NegativeInfinity else score
      }
      val chosen = scallama.topIndices(row, k)
      // Renormalizing the chosen probabilities equals a softmax over the chosen scores alone.
      scallama.loop(k) { i =>
        val score = row(chosen(i))
        val best = row(chosen(0))
        shares(i) = if score == best then 1.0 else Math.exp(score - best)
      }
      val total = scallama.sumOf(k)(shares(_))
      scallama.loop(k) { i =>
        experts(t * k + i) = chosen(i)
        weights(t * k + i) = (shares(i) / total).toFloat
      }
    }
    Routes(experts, weights)

  /** The same, with the router's gating function, normalization and scale. With `choice`, which
    * holds one number per expert, a row ranks its experts either by `sigmoid(logit) + choice`
    * (`RouterBiasSpace.Score`) or by `logit + choice` (`RouterBiasSpace.Logit`). In both cases
    * the unbiased sigmoid shares give the weights. NemoChonk puts a lower bound of `minimum` on
    * their sum.
    */
  def select(scores: Array[Float], n: Int, count: Int, used: Int, routing: ExpertRouting, choice: Option[IArray[Float]] = None, @unroll minimum: Double = 0.0): Routes =
    require(choice.forall(c => routing.gating == ExpertGating.Sigmoid && c.length == count), "a bias to choose by goes with sigmoid shares, one number per expert")
    require(routing.biasSpace == RouterBiasSpace.Score || routing.gating == ExpertGating.Sigmoid, "logit router bias goes with sigmoid shares")
    if routing.gating == ExpertGating.Softmax && routing.normalize && routing.scale == 1f then
      select(scores, n, count, used)
    else
      val k       = Math.clamp(used, 0, count)
      val experts = new Array[Int](Sizes.elements(n, k))
      val weights = new Array[Float](Sizes.elements(n, k))
      val row     = new Array[Float](count)
      val shares  = new Array[Double](k)
      val all     = if routing.gating == ExpertGating.Softmax && !routing.normalize then new Array[Double](count) else Array.emptyDoubleArray
      scallama.loop(n) { t =>
        scallama.loop(count) { i =>
          val score = scores(t * count + i)
          row(i) = if score.isNaN then Float.NegativeInfinity else score
        }
        val chosen = scallama.topIndices(choice.fold(row) { bias =>
          routing.biasSpace match
            case RouterBiasSpace.Score => Array.tabulate(count)(i => (1.0 / (1.0 + Math.exp(-row(i).toDouble))).toFloat + bias(i))
            case RouterBiasSpace.Logit => Array.tabulate(count)(i => row(i) + bias(i))
        }, k)
        if k > 0 then
          routing.gating match
            case ExpertGating.Sigmoid =>
              scallama.loop(k)(i => shares(i) = 1.0 / (1.0 + Math.exp(-row(chosen(i)).toDouble)))
            case ExpertGating.Softmax =>
              val best = row(chosen(0))
              if routing.normalize then
                scallama.loop(k) { i =>
                  val score = row(chosen(i))
                  shares(i) = if score == best then 1.0 else Math.exp(score - best)
                }
              else
                scallama.loop(count) { i =>
                  val score = row(i)
                  all(i) = if score == best then 1.0 else Math.exp(score - best)
                }
                scallama.loop(k)(i => shares(i) = all(chosen(i)))
          val total =
            routing.gating match
              case ExpertGating.Softmax if !routing.normalize => scallama.sumOf(count)(all(_)) + ShareEps
              // Mistral 5 Flash divides by the plain sum. Shares that are all zero stay zero here.
              case _ if routing.biasSpace == RouterBiasSpace.Logit => Some(scallama.sumOf(k)(shares(_))).filter(_ > 0.0).getOrElse(1.0)
              case _ => (scallama.sumOf(k)(shares(_)) + ShareEps).max(minimum)
          val normalized = routing.normalize || routing.gating == ExpertGating.Softmax
          scallama.loop(k) { i =>
            experts(t * k + i) = chosen(i)
            val share = if normalized then shares(i) / total else shares(i)
            weights(t * k + i) = (share * routing.scale).toFloat
          }
      }
      Routes(experts, weights)

/** How the energy in a band of a spectrogram is turned into a value. */
enum Loudness:
  /** The decimal logarithm of the power, after raising the power to at least `floor`. */
  case LogPower(floor: Double)

  /** The natural logarithm of the magnitude, after raising the magnitude to at least `floor`. */
  case LogMagnitude(floor: Double)

  /** The natural logarithm of the power once `added` is added to it. */
  case LogPowerAnd(added: Double)

  /** What a frequency with this power adds to its band: the magnitude (the root), or the power itself. */
  def measured(power: Double): Double = this match
    case _: LogMagnitude            => Math.sqrt(power)
    case _: LogPower | _: LogPowerAnd => power

  /** What a band's sum is turned into. */
  def heard(energy: Double): Double = this match
    case LogPower(floor)     => Math.log10(Math.max(energy, floor))
    case LogMagnitude(floor) => Math.log(Math.max(energy, floor))
    case LogPowerAnd(added)  => Math.log(energy + added)

  /** The floor, or what is added. */
  def value: Double = this match
    case LogPower(floor)     => floor
    case LogMagnitude(floor) => floor
    case LogPowerAnd(added)  => added
