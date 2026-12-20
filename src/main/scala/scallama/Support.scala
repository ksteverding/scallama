package scallama

import scallama.gguf.{GgufFile, GgufSummary}
import scallama.model.{Architecture, Identity, TestedModel, TestedModels}
import scallama.tokenizer.ChatFormat
import java.nio.file.{Files, Path}
import scala.util.Try

/** What the engine knows of a model before it runs it: whether it was tried. */
enum Support(val word: String):
  /** It is on the list of models that were tried (`TestedModels`). */
  case Tested(model: TestedModel) extends Support("tested")

  /** The engine runs its family, and this model was never tried. */
  case Untested(family: Architecture) extends Support("supported, not tested")

  /** The engine does not run its family. */
  case Unsupported(family: String) extends Support("not supported")

object Support:
  /** @param name the name the model was found by in a store, if it was found by one */
  def of(name: Option[String], file: GgufSummary): Support =
    val identity = Identity.of(name, file)
    Architecture.parse(identity.family).fold(
      _ => Unsupported(identity.family),
      // A family the engine has no pass for is not one it supports, tried or not.
      family => if family.runnable then TestedModels.find(identity).fold(Untested(family))(Tested(_)) else Unsupported(identity.family),
    )

  /** Of the model `ref` names, a name in a store or the path of a file; none where its file is not read. */
  def of(ref: String): Option[Support] =
    for
      path <- scallama.model.ModelStore.resolve(ref).toOption
      file <- Try(GgufFile.summary(path)).toOption
    yield of(Option.unless(Files.isRegularFile(Path.of(ref)))(ref), file)

  /** What a user is told at load of a model that is not on the list: nothing of one that is.
    * A family the engine does not run is refused where the model is loaded, in a line of its own.
    *
    * @param format how the model's chat format was found
    * @param tools  whether that format has tool calls here
    */
  def line(model: String, support: Support, format: ChatFormat, tools: Boolean): Option[String] = support match
    case Untested(family) => Some(Messages.untested(model, family.id, format, tools))
    case _                => None

  /** All that a user is told once at load of what the engine does not know of a model, a
    * line each: that the model was never tried, the encoders and the voice it comes with
    * and runs without, and a decoder in its package that is not used.
    *
    * @param chosen whether the user said what drafts, or that nothing does: then the decoder is not spoken of
    */
  def notes(engine: Engine, chosen: Boolean): Seq[String] =
    of(engine.modelName).flatMap(line(engine.modelName, _, engine.chatFormat, engine.supportsTools)).toSeq ++
      engine.unknownParts.lines ++ Option.unless(chosen)(PairedDecoder.line(engine.modelName)).flatten
