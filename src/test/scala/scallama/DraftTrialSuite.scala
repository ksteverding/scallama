package scallama

import scallama.backend.TrialConditions
import scallama.sampling.SamplingParams
import scallama.tokenizer.{SampledText, SpecialToken}
import scala.collection.mutable.ArrayBuffer

class DraftTrialSuite extends munit.FunSuite:
  import DraftTrial.{Rates, Result, Session}

  private final class Trial(
      millis: Seq[Int] = Seq(64, 40, 40, 64),
      change: (Int, CompletionResult) => CompletionResult = (_, answer) => answer,
      refused: (Int, Int) => Option[String] = (_, _) => None,
      other: Boolean = false,
      changedRunKey: Option[Int] = None,
      changedPlainKey: Option[Int] = None,
  ):
    val opened = ArrayBuffer.empty[Boolean]
    val requests = ArrayBuffer.empty[CompletionRequest]
    val baselines = ArrayBuffer.empty[String]
    private var closed = 0
    private var now = 0L

    private def open(paired: Boolean): Session =
      val load = opened.size
      assertEquals(closed, load)
      opened += paired
      now += 10_000_000_000L
      new Session:
        private var calls = 0
        def plainKey = if changedPlainKey.contains(load) then "other-plain" else "plain"
        def runKey = if changedRunKey.contains(load) then "other-run" else if paired then "pair-run" else "plain-run"
        def key = DraftKey(plainKey, runKey, !paired, 256)
        def maxProposals = if paired then 5 else PromptLookup.Most
        def refusal = refused(load, calls)
        def reading =
          now += 1_000_000_000L
          TrialConditions(other = other, sm = Some(1000 + calls))
        def complete(request: CompletionRequest): CompletionResult =
          calls += 1
          requests += request
          // The two requests take different times. Only their sum gives the total rate.
          now += (if calls == 1 then 8_000_000_000L else millis(load) * (if calls == 2 then 500_000L else 1_500_000L))
          val answer = CompletionResult(request.prompt.toString, FinishReason.Length, 12, 0, request.maxTokens,
            promptMillis = 1, generationMillis = 1, draftedTokens = if paired then 8 else 0, acceptedDraftTokens = if paired then 6 else 0)
          if calls == 1 then answer else change(load, answer)
        def close(): Unit = closed += 1

    def compare(exact: Boolean = false): Either[String, Result] =
      try DraftTrial.compare(open, () => now, onBaseline = baselines += _, exact = exact)
      finally assertEquals(closed, opened.size)

  test("both orders time the same prose and code requests, excluding loads, warm-up and card readings") {
    val trial = Trial()
    assertEquals(trial.compare(), Right(Result(DraftKey("plain", "plain-run", true, 256),
      DraftKey("plain", "pair-run", false, 256), Rates(1500, 2400, 2400, 1500), 32, 24)))
    assertEquals(trial.opened.toSeq, Seq(false, true, true, false))
    assertEquals(trial.baselines.toSeq, Seq("plain"))
    val groups = trial.requests.toVector.grouped(3).toVector
    assertEquals(groups.size, 4)
    assertEquals(groups.distinct.size, 1)
    val inputs = groups.head
    assertEquals(inputs.head, Bench.request(12, seed = 7001, tokens = 32))
    assertEquals(inputs.tail.map(_.prompt).distinct.size, 2)
    assert(inputs.tail.forall(r => !r.pastEnd && r.maxTokens == 96 && r.sampling == SamplingParams.Greedy))
  }

  test("a stable loss remains a measurement and a win without proposals is rejected") {
    val loss = Trial(millis = Seq(40, 64, 64, 40)).compare()
    assertEquals(loss.map(_.rates.change), Right(Some(-0.375)))
    val silent = Trial(change = (_, r) => r.copy(draftedTokens = 0, acceptedDraftTokens = 0)).compare()
    assert(silent.left.exists(_.contains("no tokens")))
  }

  test("a recommendation needs both wins above five percent and above the scatter of either side") {
    assertEqualsDouble(Rates(100, 124, 115, 100).change.get, 0.15, 1e-9)
    for rates <- Seq(Rates(100, 105, 105, 100), Rates(100, 119, 126, 116), Rates(100, 108, 122, 100)) do
      assert(rates.valid)
      assertEquals(rates.change, None)
    for bad <- Seq(0.0, -1.0, Double.NaN, Double.PositiveInfinity, Double.MaxValue) do
      val rates = Rates(0.5, bad, bad, 0.5)
      assert(!rates.valid)
      assertEquals(rates.change, None)
  }

  test("a refusal at load or after a timed answer stops the comparison and releases the session") {
    for calls <- Seq(0, 2) do
      val trial = Trial(refused = (i, n) => Option.when(i == 1 && n == calls)("draft unavailable"))
      assertEquals(trial.compare(), Left("draft unavailable"))
      assertEquals(trial.baselines.toSeq, Seq("plain"))
      assertEquals(trial.requests.size, 3 + calls)
    val failure = intercept[IllegalStateException](Trial(change = (_, _) => throw IllegalStateException("failed request")).compare())
    assertEquals(failure.getMessage, "failed request")
  }

  test("every run must give answers of the same length, and exact mode the same answers") {
    assert(Trial(change = (_, r) => r.copy(completionTokens = 63)).compare().isLeft)
    assert(Trial(change = (_, r) => r.copy(acceptedDraftTokens = 9)).compare().isLeft)
    // A pass of another width can round a near tie the other way, in any of the four loads.
    for load <- 0 to 3 do
      def differs = Trial(change = (i, r) => if i == load then r.copy(sampled = SampledText("different", Vector.empty)) else r)
      assert(differs.compare().isRight)
      assert(differs.compare(exact = true).left.exists(_.contains("exact greedy answers")))
    val changed = Trial(change = (i, r) =>
      if i == 3 then r.copy(sampled = SampledText(r.text, Vector(SpecialToken(1, 0, 1)))) else r)
    assert(changed.compare(exact = true).isLeft)
    def nearTie = Trial(change = (i, r) => if i == 1 || i == 2 then r.copy(sampled = SampledText("near-tie", Vector.empty)) else r)
    assert(nearTie.compare(exact = false).isRight)
    assert(nearTie.compare(exact = true).left.exists(_.contains("exact greedy answers")))
  }

  test("reject a changed key on either side, disturbed readings, unsteady rates and a stopped clock") {
    for load <- Seq(2, 3) do assert(Trial(changedRunKey = Some(load)).compare().isLeft)
    assert(Trial(changedPlainKey = Some(3)).compare().isLeft)
    assert(Trial(other = true).compare().left.exists(_.contains("another compute process")))
    assert(Trial(millis = Seq(64, 40, 50, 64)).compare().isLeft)
    assert(Trial(millis = Seq(0, 40, 40, 64)).compare().isLeft)
  }

  test("short answers, a win with no accepted tokens and inconsistent counts do not earn a recommendation") {
    val short = Trial(change = (_, r) => r.copy(finish = FinishReason.Stop, completionTokens = 12))
    assert(short.compare().left.exists(_.contains("Too few rounds")))
    assert(Trial(change = (_, r) => r.copy(acceptedDraftTokens = 0)).compare().isLeft)
    val lookup = Trial(change = (_, r) => r.copy(draftedTokens = 72, acceptedDraftTokens = 60))
    assert(lookup.compare().isRight)
  }

  test("the first token from the prompt does not count as a decoding round") {
    val short = Trial(change = (_, r) => r.copy(finish = FinishReason.Stop, completionTokens = 16))
    assert(short.compare().left.exists(_.contains("Too few rounds")))
    assertEquals(short.opened.toSeq, Seq(false))
  }

  test("the comparison uses the normal lookup policy even though the main benchmark turns lookup off") {
    import scallama.backend.MeasureMode
    model.SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true) { file =>
      val config = model.ModelConfig.fromGguf(file)
      for setting <- Seq(None, Some("0"), Some("1")) do
        assertEquals(PromptLookup.chosen(config, setting, MeasureMode.ForDraft), PromptLookup.chosen(config, setting))
      assertEquals(PromptLookup.chosen(config, None, MeasureMode.ForReport), None)
      assert(PromptLookup.chosen(config, None, MeasureMode.ForDraft).nonEmpty)
    }
  }

  test("a verified end token counts as accepted without adding text to the completion") {
    val trial = Trial(change = (_, r) =>
      val all = if r.draftedTokens > 0 then 96 else 0
      r.copy(finish = FinishReason.Stop, completionTokens = 95, draftedTokens = all, acceptedDraftTokens = all, stoppedBy = Some(5)))
    assertEquals(trial.compare().map(_.accepted), Right(384))
  }

  test("the cost of a draft that never clears its confidence threshold can still be a loss") {
    val trial = Trial(millis = Seq(40, 64, 64, 40), change = (_, r) => r.copy(draftedTokens = 0, acceptedDraftTokens = 0))
    assertEquals(trial.compare().map(_.rates.change), Right(Some(-0.375)))
  }

  test("matching text with a different stopping token cannot confirm an exact answer") {
    val trial = Trial(change = (_, r) => r.copy(finish = FinishReason.Stop, completionTokens = 80,
      stoppedBy = Some(if r.draftedTokens > 0 then 1 else 2)))
    assert(trial.compare(exact = true).left.exists(_.contains("exact greedy answers")))
  }
