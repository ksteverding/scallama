package scallama

import scallama.gguf.{GgufFile, GgufSummary}
import scallama.model.{Architecture, Identity, LightningConfig, TestedModel, TestedModels}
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
  private[scallama] val MtpIgnored = "MTP layer not used"

  private[scallama] def unusedPrediction(engine: Engine): Option[String] =
    Option.when(engine.config.lightning.exists(_.prediction.isDefined) && !engine.speculating)(MtpIgnored)

  /** @param name the name the model was found by in a store, if it was found by one */
  def of(name: Option[String], file: GgufSummary): Support =
    val identity = Identity.of(name, file)
    Architecture.parse(identity.family).fold(
      _ => Unsupported(identity.family),
      family =>
        if !family.runnable then Unsupported(identity.family)
        // The checks for Lightning's 30b tag cover the Q4_0 file without the prediction layer.
        else if LightningConfig.hasPrediction(file) then Untested(family)
        else TestedModels.find(identity).fold(Untested(family))(Tested(_)),
    )

  /** The support of the model that `ref` names. `ref` is either a name in a store or a file
    * path. Returns None if the model's file cannot be read.
    */
  def of(ref: String): Option[Support] =
    for
      path <- scallama.model.ModelStore.resolve(ref).toOption
      file <- Try(GgufFile.summary(path)).toOption
    yield of(Option.unless(Files.isRegularFile(Path.of(ref)))(ref), file)

  /** What the user is told at load for a model that is not on the list. Nothing is said for a
    * model that is on it. A family the engine does not run is refused where the model is
    * loaded, in a line of its own.
    *
    * @param format how the model's chat format was found
    * @param tools  whether that format has tool calls here
    */
  def line(model: String, support: Support, format: ChatFormat, tools: Boolean): Option[String] = support match
    case Untested(family) => Some(Messages.untested(model, family.id, format, tools))
    case _                => None

  /** All the lines the user is told once at load about what the engine does not know of a
    * model. There is one line for each: that the model was never tried, the encoders and the
    * voice that come with the model and that the engine runs without, and a decoder in the
    * model's package or a prediction layer in its file that is not used.
    *
    * @param chosen whether the user specified what drafts, or that nothing does: then the
    *               packaged decoder is not mentioned
    */
  def notes(engine: Engine, chosen: Boolean): Seq[String] =
    of(engine.modelName).flatMap(line(engine.modelName, _, engine.chatFormat, engine.supportsTools)).toSeq ++
      engine.unknownParts.lines ++ unusedPrediction(engine) ++ Option.unless(chosen)(PairedDecoder.line(engine.modelName)).flatten
