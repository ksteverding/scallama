package scallama

import scallama.backend.MeasureMode
import scallama.cuda.FileStore
import scallama.model.ModelStore
import scala.util.Try

/** The extra comparison for a named, independent drafter. At most one engine owns
  * the card at a time, including the ordinary benchmark that runs before this.
  */
private[scallama] object DraftBench:
  def session(model: String, options: EngineOptions, paired: Boolean): DraftTrial.Session =
    val settings = options.copy(measuring = MeasureMode.ForDraft, assistantAsComes = !paired,
      draftModel = options.draftModel.filter(_ => paired))
    val engine = Engine.load(model, settings)
    new DraftTrial.Session:
      def close(): Unit = engine.close()
      def key = engine.draftKey.getOrElse(throw IllegalStateException("No stable card, model or calibration identity."))
      def reading = engine.draftConditions
      def refusal = engine.encoderDeviceError.orElse(engine.assistantLeftOut).orElse {
        if paired then Option.when(engine.assistantMode != EngineLoader.DraftMode.Standalone.label)("The named draft was unavailable.")
        else Option.when(engine.speculating)("The target already has an assistant.")
      }
      def maxProposals =
        if !paired then if engine.promptLookup then PromptLookup.Most else 0
        else if engine.denseSaid.isDefined then settings.splitDraftWidth
        else settings.draftLength.min(Int.MaxValue - 1)
      def complete(request: CompletionRequest) = engine.complete(request)().fold(e => throw IllegalStateException(e.message), identity)

  def run(model: String, name: String, options: EngineOptions, say: String => Unit): Unit =
    say(s"Comparing one active request including prompt time (--parallel ${options.parallel}). ${DraftList.Memory}")
    val kept = FileStore.byDefault
    val records = DraftRecords(kept)
    def path(ref: String) = ModelStore.resolve(ref).fold(e => throw UsageError(e), identity)
    def compare() =
      val target = DraftDescription.read(path(model), kept)
      val draft = DraftDescription.read(path(name), kept)
      require(target.matches(draft), "The two files need complete matching vocabularies.")
      def unchanged(ref: String, stamp: ModelStamp) = ModelStamp.read(path(ref), stamp.parts).contains(stamp)
      for
        trial <- DraftTrial.compare(session(model, options, _), onBaseline = records.remove(_, draft.stamp), exact = options.exact)
        _ <- Either.cond(unchanged(model, target.stamp) && unchanged(name, draft.stamp), (), "The model files changed.")
      yield
        val entry = DraftRecords.Entry(name, draft.stamp, trial.plain.run, trial.paired.run, trial.plain.lookup, trial.rates, trial.accepted)
        val saved = records.save(trial.plain.target, entry)
        val r = trial.rates
        val lookup = if trial.plain.lookup then "on" else "off"
        say(f"  Without draft (prompt lookup $lookup, ${trial.plain.context} positions): ${r.plain1}%.2f and ${r.plain2}%.2f tokens/s")
        say(f"  With draft (${trial.paired.context} positions): ${r.paired1}%.2f and ${r.paired2}%.2f tokens/s, ${trial.accepted} of ${trial.drafted} proposals accepted")
        val change = r.change.fold("No clear change")(difference)
        say(s"  $change in these requests. ${if saved then "Comparison saved." else "Comparison was not saved."}")

    Try(compare()).toEither.left.map(Messages.text).flatten.left.foreach(why => say(s"No draft comparison saved. $why"))

  def difference(change: Double): String =
    val direction = if change > 0 then "faster" else "slower"
    f"${math.abs(change) * 100}%.1f%% $direction"
