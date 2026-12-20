package scallama

import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.tokenizer.{Message, Role}

/** KL(reference || candidate) over the full vocabulary at temperature one, in nats.
  * A different winner must itself lie within the fixed reference gap. The fast mode's bound:
  * that winner rule at every position, and a KL of at most `ceiling`, or `expertsCeiling` for a
  * mixture of experts, whose router can take another expert at a near tie
  * and carry the change through the later layers.
  */
final case class PredictionDifference(reference: Int, candidate: Int, gap: Double, candidateGap: Double, kl: Double):
  def same: Boolean = reference == candidate
  def nearTie: Boolean = !same && candidateGap <= PredictionDifference.tieGap
  def within(klCeiling: Double): Boolean = (same || nearTie) && kl <= klCeiling
  def accepted: Boolean = within(PredictionDifference.ceiling)
  def acceptedWithExperts: Boolean = within(PredictionDifference.expertsCeiling)

object PredictionDifference:
  private val settings = ujson.read(Files.readString(Path.of("tools/measure/fixtures/verify-logprobs.json")))
  val ceiling = settings("kl_ceiling").num
  val expertsCeiling = settings("experts_kl_ceiling").num
  val tieGap = settings("tie_gap").num
  val prompts = settings("prompts").obj.toMap.view.mapValues(_.str).toMap
  private val templated = settings("templated").arr.map(_.str).toSet

  /** The release prompts in name order, as `model` is checked with them: raw text, or one user
    * turn in the model's chat template for a model listed as `templated`. Raw text makes such
    * a model's prediction swing on arithmetic differences that the bound is not about
    * (docs/model-validation.md).
    */
  def promptsFor(model: String): Vector[(String, Prompt)] =
    prompts.toVector.sortBy(_._1).map { (name, text) =>
      name -> (if templated(model) then Prompt.Chat(Seq(Message(Role.User, text))) else Prompt.Raw(text))
    }

  /** Use the same model and launch plan as the server. Constructing a
    * backend without the model header can select a different row precision.
    */
  def cuda(model: String, prompts: Seq[Prompt]): Seq[PredictionDifference] =
    def scores(exact: Boolean) =
      val options = EngineOptions(device = Device.Cuda, contextSize = 1024, exact = exact)
      Using.resource(Engine.load(model, options)) { engine =>
        val n = engine.config.vocabSize
        prompts.map { prompt =>
          val pairs = engine.nextTokenLogProbs(prompt, n).fold(e => throw AssertionError(e.toString), identity)
          val values = Array.fill(n)(Float.NaN)
          for (id, logProb) <- pairs do values(id) = logProb.toFloat
          values
        }
      }
    scores(true).zip(scores(false)).map((a, b) => PredictionDifference(a, b))

  def apply(ref: Array[Float], got: Array[Float]): PredictionDifference =
    require(ref.length == got.length && ref.length >= 2)
    predicted("reference", ref)
    predicted("candidate", got)
    val top = topIndices(ref, 2)
    val candidate = argMax(got)
    val left = ref(top(0)).toDouble
    val right = got(candidate).toDouble
    val p = sumOf(ref.length)(i => math.exp(ref(i) - left))
    val q = sumOf(got.length)(i => math.exp(got(i) - right))
    val weighted = sumOf(ref.length) { i =>
      val a = ref(i) - left
      math.exp(a) * (a - (got(i) - right))
    }
    val kl = math.max(0.0, weighted / p + math.log(q) - math.log(p))
    PredictionDifference(top(0), candidate, left - ref(top(1)), left - ref(candidate), kl)

  /** A side that computed nothing is not compared: zeros against zeros have KL 0 and the
    * same winner, and passed for three days (the layer replay, 2 to 5 December 2026).
    */
  private def predicted(side: String, logits: Array[Float]): Unit =
    val bad = logits.indexWhere(!_.isFinite)
    require(bad < 0, s"the $side has a logit that is not finite (${logits(bad.max(0))} at token $bad): there is no prediction to compare")
    require(logits.exists(_ != logits(0)),
      s"the $side's ${logits.length} logits are all equal (${logits(0)}): nothing was computed, so there is no prediction to compare")

  def report(label: String, diffs: Seq[PredictionDifference]): String =
    val worst = diffs.maxBy(_.kl)
    val position = diffs.indexOf(worst) + 1
    val ties = diffs.zipWithIndex.collect { case (d, i) if d.nearTie =>
      f"${i+1}:${d.reference}/${d.candidate} (reference gap ${d.candidateGap}%.5f)"
    }
    f"$label top=${diffs.count(_.same)}/${diffs.size} near ties=${ties.mkString("[", ", ", "]")} " +
      f"KL mean=${diffs.map(_.kl).sum / diffs.size}%.8g max=${worst.kl}%.8g at $position"
