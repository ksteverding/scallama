package scallama

import scallama.cuda.FileStore
import scallama.gguf.GgufFile
import scallama.model.ModelStore
import java.nio.file.{Files, Path}
import scala.util.Try

/** What a user is told once, at load, about a draft or a missing assistant. */
object DraftHint:
  /** The architecture name that a Gemma 4 from Ollama's registry has in its weights header.
    * The assistant itself, which the user would have to name, has another name.
    */
  private val Gemma4 = "gemma4"

  /** A hint names only a draft that won both comparisons against this load. A named
    * draft gets its own result, including a loss, and a warning about context.
    */
  def line(engine: Engine, options: EngineOptions): Option[String] =
    val named = options.draftModel.nonEmpty && engine.assistantMode == EngineLoader.DraftMode.Standalone.label
    def result = engine.draftKey.flatMap { key =>
      val entries = DraftRecords(FileStore.byDefault).entries(key.target)
      if named then active(key, entries)
      else suggest(key, entries, options.parallel, ModelStore.roots).filter { _ =>
        val facts = SpeculationFacts(PairedDecoder.usable(engine.modelName).nonEmpty,
          engine.config.causal && engine.config.pooling.isEmpty && engine.config.decision.isEmpty,
          engine.config.remembers, engine.weightBytes)
        Speculation.choose(facts, options, engine.prefixSharing) == Speculation.DraftHint
      }
    }
    if named then Try(result).toOption.flatten.orElse(Some(DraftList.Memory))
    else if options.assistantAsComes && !engine.speculating && engine.assistantLeftOut.isEmpty then Try(result).toOption.flatten
    else None

  private[scallama] def active(key: DraftKey, entries: Seq[DraftRecords.Entry]): Option[String] =
    entries.find(_.pairedKey == key.run).flatMap { entry =>
      entry.rates.change.map(change => Messages.draftHint(None, entry.lookup, change))
    }

  private[scallama] def suggest(key: DraftKey, entries: Seq[DraftRecords.Entry], parallel: Int, roots: Seq[Path]): Option[String] =
    val choices = entries.filter(e => e.plainKey == key.run && e.accepted > 0).flatMap { entry =>
      entry.rates.change.filter(_ > 0).map(entry -> _)
    }
    choices.sortBy((_, gain) => -gain).collectFirst {
      case (entry, gain) if available(entry, roots) =>
        val name = entry.name
        val argument = if name.matches("[a-zA-Z0-9_./:+-]+") then name else "'" + name.replace("'", "'\\''") + "'"
        val slots = if parallel > 1 then s" --parallel $parallel" else ""
        Messages.draftHint(Some(s"--draft $argument$slots"), entry.lookup, gain)
    }

  private def available(entry: DraftRecords.Entry, roots: Seq[Path]): Boolean =
    val name = entry.name
    name != "on" && name != "off" && !name.startsWith("-") && !name.exists(_.isControl) &&
      Try(ModelStore.resolve(name, roots).toOption.flatMap(ModelStamp.read(_, entry.stamp.parts)).contains(entry.stamp)).getOrElse(false)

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
