package scallama

import scallama.backend.TrialConditions
import scallama.sampling.SamplingParams
import scala.util.Using

/** Compares a target alone and with a draft. Each load gets its own warm-up.
  * The timed requests include reading the prompt, which the draft also needs.
  */
private[scallama] object DraftTrial:
  trait Session extends AutoCloseable:
    def complete(request: CompletionRequest): CompletionResult
    def reading: TrialConditions
    def key: DraftKey
    def maxProposals: Int
    def refusal: Option[String]

  final case class Rates(plain1: Double, paired1: Double, paired2: Double, plain2: Double):
    def valid: Boolean =
      !Comparison.disturbedPair(plain1, paired1, paired2, plain2) &&
        Seq(paired1 / plain1, paired2 / plain2).forall(r => r.isFinite && r > 0)

    /** Only call a difference when both orders clear the larger of the observed scatter
      * and a chosen five percent margin. Use the smaller change in either direction.
      */
    def change: Option[Double] =
      val ratios = Seq(paired1 / plain1, paired2 / plain2)
      val margin = Comparison.threshold(Seq(Seq(plain1, plain2), Seq(paired1, paired2))).max(0.05)
      if valid && ratios.min > 1 + margin then Some(ratios.min - 1)
      else Option.when(valid && ratios.max < 1 - margin)(ratios.max - 1)

  final case class Result(plain: DraftKey, paired: DraftKey, rates: Rates, drafted: Int, accepted: Int)

  private val Warm = Bench.request(12, seed = 7001, tokens = 32)
  private val Requests = Vector(
    "By the time the morning train arrived, the market square was already busy. A baker",
    "def count_words(text):\n    counts = {}\n    for word in text.split():\n",
  ).map(text => CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = 96, cacheSalt = text))

  private final case class Sample(answer: CompletionResult, nanos: Long)
  private final case class Run(key: DraftKey, samples: Vector[Sample]):
    val lengths = samples.map(_.answer.completionTokens)
    // A round emits at most one non-proposal, and at most the proposal limit plus one.
    // Count a lower bound even for a resident one-slot draft, which saves the bonus.
    def rounds(limit: Int): Int =
      val decoded = lengths.map(_ - 1) // The prompt can already give the first token.
      (decoded.sum - accepted).max(decoded.map(n => Math.ceilDiv(n, limit + 1)).sum)
    val answers = samples.map { sample =>
      val r = sample.answer
      (r.sampled, r.finish, r.stoppedBy)
    }
    val drafted = samples.map(_.answer.draftedTokens).sum
    val accepted = samples.map(_.answer.acceptedDraftTokens).sum
    val rate = 1e9 * samples.map(_.answer.completionTokens).sum / samples.map(_.nanos.toDouble).sum

  private def checked(session: Session, request: CompletionRequest, answer: CompletionResult): Either[String, Unit] =
    val accepted = answer.acceptedDraftTokens
    // A verified EOS counts as accepted but ends the answer before Job.accept.
    val sampled = answer.completionTokens + answer.stoppedBy.size
    session.refusal
      .orElse(Option.when(answer.completionTokens <= 0 || answer.completionTokens > request.maxTokens ||
        (answer.finish != FinishReason.Length && answer.finish != FinishReason.Stop) ||
        (answer.finish == FinishReason.Length && answer.completionTokens != request.maxTokens) || answer.leftOut != 0)(
        "An answer was empty or did not fit in the context."))
      .orElse(Option.when(accepted < 0 || accepted > answer.draftedTokens || accepted > sampled)(
        "The reported draft counts are inconsistent.")).toLeft(())

  private def timed(session: Session, request: CompletionRequest, clock: () => Long): Either[String, Sample] =
    val measured = TrialConditions.once(() => session.reading.withoutClocks) {
      val start = clock()
      val answer = session.complete(request)
      Sample(answer, clock() - start)
    }
    val sample = measured.value
    for
      _ <- checked(session, request, sample.answer)
      _ <- measured.reason.toLeft(())
      _ <- Either.cond(sample.nanos > 0, (), "The request took no measurable time.")
    yield sample

  def compare(open: Boolean => Session, clock: () => Long = () => System.nanoTime(),
      onBaseline: String => Unit = _ => (), exact: Boolean = false): Either[String, Result] =
    def run(paired: Boolean) = Using.resource(open(paired)) { session =>
      for
        _ <- session.refusal.toLeft(())
        _ <- checked(session, Warm, session.complete(Warm))
        samples <- Requests.traverse(timed(session, _, clock))
        result = Run(session.key, samples)
        _ <- Either.cond(result.rounds(session.maxProposals) >= DraftLength.PairTrial, (), "Too few rounds to compare.")
      yield result
    }

    // Reverse the second pair so that warming up cannot win on order alone.
    // How many tokens a pass checks depends on the times measured so far, with prompt lookup too.
    // Passes of other widths round differently, and at a near tie another word can win. So only
    // --exact, which rules that out, asks for the same words. The lengths always have to agree.
    for
      plain1 <- run(paired = false)
      _ = onBaseline(plain1.key.target)
      paired1 <- run(paired = true)
      paired2 <- run(paired = true)
      plain2 <- run(paired = false)
      _ <- Either.cond(Seq(plain2, paired1, paired2).forall(_.key.target == plain1.key.target) &&
        plain1.key.run == plain2.key.run && paired1.key.run == paired2.key.run,
        (), "The model, device or settings changed between loads.")
      _ <- Either.cond(Seq(plain2, paired1, paired2).forall(_.lengths == plain1.lengths), (), "The answer lengths differed.")
      _ <- Either.cond(!exact || Seq(plain2, paired1, paired2).forall(_.answers == plain1.answers),
        (), "The exact greedy answers differed between runs.")
      rates = Rates(plain1.rate, paired1.rate, paired2.rate, plain2.rate)
      _ <- Either.cond(rates.valid, (), "The repeated timings varied too much.")
      // Even if no guess cleared the confidence threshold, the draft can have
      // taken time to follow the prompt and the tokens delivered by the target.
      _ <- Either.cond(rates.change.exists(_ < 0) || (paired1.drafted > 0 && paired2.drafted > 0),
        (), "The draft proposed no tokens during a timed run.")
      _ <- Either.cond(!rates.change.exists(_ > 0) || (paired1.accepted > 0 && paired2.accepted > 0),
        (), "The draft had no tokens accepted in a timed run.")
    yield Result(plain1.key, paired1.key, rates, paired1.drafted + paired2.drafted, paired1.accepted + paired2.accepted)
