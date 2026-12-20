package scallama

import scallama.gguf.{GgufFile, GgufSummary}
import scallama.model.{ModelStore, StoredModel}
import java.nio.file.{Files, Path}
import scala.util.{Try, Using}

/** What a user is told, once at load, of a model that could have a draft model and has none. */
object DraftHint:
  /** What a Gemma 4 from Ollama's registry is called in the header of its weights; the
    * assistant itself, which the user would have to name, is another name.
    */
  private val Gemma4 = "gemma4"

  /** The default draft length, taken from `EngineOptions` rather than repeated here. */
  private val draftLength = EngineOptions.DefaultDraftLength

  /** What the engine's own check of two vocabularies rests on, as far as the headers say it
    * without their words: the kind of tokenizer, how many tokens there are and which ends a text.
    */
  private def vocabulary(file: GgufSummary) =
    (file.string("general.architecture"), file.string("tokenizer.ggml.model"), file.lists.get("tokenizer.ggml.tokens"), file.number("tokenizer.ggml.eos_token_id"))

  /** The model of `models` that may draft for the one in `target`: the smallest that writes
    * text, whose file is small enough a share of the target's (`withinShare`) and whose
    * header names the same architecture and the same vocabulary. Whether the words are the
    * same the engine finds out when it loads the two; the headers are read without them.
    */
  def candidate(target: Path, models: Seq[StoredModel]): Option[String] =
    for
      own  <- Try(GgufFile.summary(target)).toOption
      size <- Try(Files.size(target)).toOption
      if own.string("general.architecture").isDefined && own.lists.contains("tokenizer.ggml.tokens")
      found <- models
        .filter(model => model.weights != target && Try(Files.size(model.weights)).toOption.exists(draftSize => withinShare(draftSize, size)))
        .sortBy(model => Files.size(model.weights) -> model.name)
        .find(model => ListCommand.described(model).kind == ModelKind.Text && Try(GgufFile.summary(model.weights)).toOption.exists(vocabulary(_) == vocabulary(own)))
    yield found.name

  /** Whether a draft model whose file is `draftBytes` is small enough a share of the
    * target's `targetBytes` to be worth naming. A decoding step is bound by reading the
    * weights, so a draft step costs about (draft bytes / target bytes) of a target step.
    * A round drafts up to `draftLength` tokens (the default in `EngineOptions`) one after
    * another, then the target verifies them in one pass that costs about one plain step, so
    * a round costs about `1 + draftLength * share` target steps and must yield clearly
    * more than that many tokens to win. The largest share at which a round costs at most
    * half a verification pass is `share <= 1 / (2 * draftLength)`, i.e.
    * `draftBytes * 2 * draftLength <= targetBytes`.
    *
    * Evidence: qwen3:0.6b drafting for qwen3:14b, share about 0.05, won 1.3 to 2.05 times;
    * llama3.2:1b for llama3.2:3b, share about 0.65, lost (0.76 to 0.90 times, drafting
    * 58 to 70% of the time). The bound lies between these two shares and has not been
    * measured.
    */
  def withinShare(draftBytes: Long, targetBytes: Long): Boolean =
    draftBytes * 2 * draftLength <= targetBytes

  /** The line for `engine`, where one is due: the model has no assistant of its own, the
    * engine serves one request at a time and a draft model is not excluded.
    */
  def line(engine: Engine, options: EngineOptions, models: => Seq[StoredModel] = ModelStore.stored): Option[String] =
    ModelStore.resolve(engine.modelName).toOption.flatMap { weights =>
      val facts = SpeculationFacts(
        paired = PairedDecoder.usable(engine.modelName).isDefined,
        generates = engine.config.causal && engine.config.pooling.isEmpty && engine.config.decision.isEmpty,
        remembers = engine.config.remembers,
        bytes = Try(Files.size(weights)).getOrElse(0L),
        together = PairedDecoder.together(engine.modelName),
      )
      Option.when(Speculation.choose(facts, options, engine.prefixSharing) == Speculation.DraftHint) {
        val small = candidate(weights, models)
        val priced = for
          name <- small if engine.denseSaid.isDefined
          path <- ModelStore.resolve(name).toOption
          line <- Try(Using.resource(GgufFile.open(path))(engine.draftPrice)).toOption.flatten
        yield s"With --draft $name, $line"
        priced.getOrElse(Messages.draftHint(engine.modelName, small))
      }
    }

  /** An eligible model that runs without its declared draft names the missing file.
    * An Ollama Gemma 4 copy from before the registry added the layer gets its own notice.
    */
  def missingAssistant(model: String, options: EngineOptions, sharing: Boolean, drafting: Boolean, roots: Seq[Path] = ModelStore.roots): Option[String] =
    if drafting || !Speculation.choosesPaired(options, sharing) || Files.isRegularFile(Path.of(model)) then None
    else ModelStore.packagedAssistant(model, roots) match
      case Left(said) => Some(said)
      case Right(None) if ModelStore.manifest(model).startsWith("manifests/registry.ollama.ai/") =>
        ModelStore.resolve(model, roots).toOption.filter { weights =>
          Try(GgufFile.summary(weights)).toOption.exists(_.string("general.architecture").contains(Gemma4))
        }.map(_ => Messages.assistantMissing(model))
      case _ => None
