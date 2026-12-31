package scallama

import scallama.gguf.{GgufFile, GgufSummary}
import scallama.model.{ModelStore, StoredModel}
import java.nio.file.{Files, Path}
import scala.util.{Try, Using}

/** What a user is told once, at load, about a model that could have a draft model but has none. */
object DraftHint:
  /** The architecture name that a Gemma 4 from Ollama's registry has in its weights header.
    * The assistant itself, which the user would have to name, has another name.
    */
  private val Gemma4 = "gemma4"

  /** The default draft length, taken from `EngineOptions` rather than repeated here. */
  private val draftLength = EngineOptions.DefaultDraftLength

  /** What the engine's own check of two vocabularies compares, as far as the headers give
    * it without the token words: the architecture, the kind of tokenizer, how many tokens
    * there are, and which token ends a text.
    */
  private def vocabulary(file: GgufSummary) =
    (file.string("general.architecture"), file.string("tokenizer.ggml.model"), file.lists.get("tokenizer.ggml.tokens"), file.number("tokenizer.ggml.eos_token_id"))

  /** The model in `models` that may draft for the one in `target`. It is the smallest model
    * that writes text, whose file is small enough a share of the target's (`withinShare`),
    * and whose header names the same architecture and the same vocabulary. The engine finds
    * out whether the token words are the same when it loads the two models; the headers are
    * read without the words.
    */
  def candidate(target: Path, models: Seq[StoredModel]): Option[String] =
    for
      own  <- Try(GgufFile.summary(target)).toOption
      if own.string("general.architecture").isDefined && own.lists.contains("tokenizer.ggml.tokens")
      found <- models
        .filter(model => model.weights != target && Try(Files.size(model.weights)).toOption.exists(draftSize => withinShare(draftSize, own.bytes)))
        .sortBy(model => Files.size(model.weights) -> model.name)
        .find(model => ListCommand.described(model).kind == ModelKind.Text && Try(GgufFile.summary(model.weights)).toOption.exists { draft =>
          // The size above is that of the first part where the model is split.
          withinShare(draft.bytes, own.bytes) && vocabulary(draft) == vocabulary(own)
        })
    yield found.name

  /** Whether a draft model whose file is `draftBytes` is small enough a share of the
    * target's `targetBytes` to be worth naming. A decoding step is limited by how long it
    * takes to read the weights, so one draft step costs about (draft bytes / target bytes)
    * of one target step. A round drafts up to `draftLength` tokens (the default in
    * `EngineOptions`) one after another. The target then verifies them in one pass that
    * costs about one plain step. So a round costs about `1 + draftLength * share` target
    * steps and must yield clearly more tokens than that to win. The largest share at which
    * a round costs at most half a verification pass is `share <= 1 / (2 * draftLength)`,
    * that is, `draftBytes * 2 * draftLength <= targetBytes`.
    *
    * Evidence: qwen3:0.6b drafting for qwen3:14b, share about 0.05, won 1.3 to 2.05 times.
    * llama3.2:1b for llama3.2:3b, share about 0.65, lost (0.76 to 0.90 times, drafting
    * 58 to 70% of the time). The bound lies between these two shares and has not been
    * measured.
    */
  def withinShare(draftBytes: Long, targetBytes: Long): Boolean =
    draftBytes * 2 * draftLength <= targetBytes

  /** The line for `engine`, when one is due: the model has no assistant of its own, the
    * engine serves one request at a time, and a draft model is not excluded.
    */
  def line(engine: Engine, options: EngineOptions, models: => Seq[StoredModel] = ModelStore.stored): Option[String] =
    ModelStore.resolve(engine.modelName).toOption.flatMap { weights =>
      val facts = SpeculationFacts(
        paired = PairedDecoder.usable(engine.modelName).isDefined,
        generates = engine.config.causal && engine.config.pooling.isEmpty && engine.config.decision.isEmpty,
        remembers = engine.config.remembers,
        bytes = engine.weightBytes,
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

  /** An eligible model that runs without its declared draft gets a message naming the missing
    * file. An Ollama Gemma 4 copy from before the registry added the layer gets its own
    * notice.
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
