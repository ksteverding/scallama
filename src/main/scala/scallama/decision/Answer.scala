package scallama.decision

/** What a decision model says to a question. Probabilities are in the order of the options. */
enum Answer:
  /** The answer to a yes-or-no question: the probability of yes. The protocol calls this kind `noul`. */
  case Noul(yes: Double)

  /** @param confidence how far the most likely option is above an even chance, from 0 to 1 */
  case Choice(chosen: String, probabilities: Seq[(String, Double)], confidence: Double)

  /** @param expected   the mean level
    * @param legend     what each level means, as the request said
    * @param confidence from 0 to 1: how closely the probabilities gather around the likeliest level
    *                   (see `byLead`)
    */
  case Score(expected: Double, legend: Seq[(String, ujson.Value)], probabilities: Seq[(String, Double)], confidence: Double)

  /** As the `/v1/systemone` protocol writes it. */
  def toJson: ujson.Obj = this match
    case Noul(yes) => ujson.Obj("type" -> "noul", "noul" -> yes)
    case Choice(chosen, probabilities, confidence) =>
      ujson.Obj("type" -> "choice", "choice" -> chosen, "probabilities" -> ujson.Obj.from(probabilities.map((k, p) => k -> ujson.Num(p))), "confidence" -> confidence)
    case Score(expected, legend, probabilities, confidence) =>
      ujson.Obj(
        "type"          -> "score",
        "score"         -> expected,
        "legend"        -> ujson.Obj.from(legend),
        "probabilities" -> ujson.Obj.from(probabilities.map((k, p) => k -> ujson.Num(p))),
        "confidence"    -> confidence,
      )

/** The answers to the questions of a request, by their names, and how many tokens the model
  * read for them.
  */
final case class Decisions(answers: Seq[(String, Answer)], tokens: Int)

object Answer:
  /** The answer to `question`, from the model's score for each of its options. The scores are
    * divided by `temperature` before the softmax. That number was fitted for the model, so that
    * its probabilities are calibrated.
    */
  def of(question: Question, scores: Seq[Double], temperature: Double, certainty: Certainty = byLead, legendAsText: Boolean = false): Answer =
    require(scores.length == question.options.length && scores.nonEmpty, "one score per option")
    val keys    = question.options.map(_.key)
    val peak    = scores.max
    val weights = scores.map(score => Math.exp((score - peak) / temperature))
    val total   = weights.sum
    val probs   = weights.map(_ / total)
    def sure    = if probs.length < 2 then 1.0 else certainty(question.kind, probs)
    question.kind match
      case QuestionKind.Noul   => Noul(probs(keys.indexOf("true")))
      case QuestionKind.Choice => Choice(keys(probs.indexOf(probs.max)), keys.zip(probs), sure)
      case QuestionKind.Score =>
        val legend = question.options.map(o => o.key -> (if legendAsText && o.description.strOpt.isEmpty then ujson.Str(ujson.write(sorted(o.description))) else o.description))
        Score(probs.indices.map(i => i * probs(i)).sum, legend, keys.zip(probs), sure)

  /** How sure an answer is, from 0 to 1, given the kind of question and these probabilities. */
  type Certainty = (QuestionKind, Seq[Double]) => Double

  /** For a choice, how far the likeliest option is above an even chance. For a scale, 1 minus a
    * quotient: the mean distance of the probabilities from the likeliest level, divided by the
    * mean distance of equally likely levels from the middle of the scale.
    */
  val byLead: Certainty = (kind, probs) =>
    val n = probs.length
    if kind == QuestionKind.Score then
      val best   = probs.indexOf(probs.max)
      val spread = probs.indices.map(i => probs(i) * Math.abs(i - best)).sum
      val even   = probs.indices.map(i => Math.abs(i - (n - 1) / 2.0) / n).sum
      Math.max(0.0, 1.0 - spread / even)
    else Math.max(0.0, (probs.max - 1.0 / n) / (1.0 - 1.0 / n))

  /** 1 minus the entropy of the probabilities divided by the highest entropy they could have. */
  val byEntropy: Certainty = (_, probs) =>
    Math.clamp(1.0 - probs.filter(_ > 0).map(p => -p * Math.log(p)).sum / Math.log(probs.length), 0.0, 1.0)

  /** A JSON value with the keys of its objects in order. */
  private def sorted(value: ujson.Value): ujson.Value = value match
    case ujson.Obj(fields) => ujson.Obj.from(fields.toSeq.sortBy(_(0)).map((key, item) => key -> sorted(item)))
    case ujson.Arr(items)  => ujson.Arr.from(items.map(sorted))
    case other             => other

  /** The name under which a model's file gives the temperature for questions with `options`
    * options. Temperatures were fitted separately for few options and for many.
    */
  def bucket(options: Int): String = if options <= 2 then "2" else if options <= 5 then "3_5" else if options <= 10 then "6_10" else "11"
