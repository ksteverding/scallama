package scallama

import scallama.audio.AudioInput
import scallama.gguf.{GgufFile, GgufSummary, MetaValue}
import scallama.model.{Architecture, DecisionKind, LightningConfig, ModelStore, Pooling, StoredModel}
import scallama.tokenizer.Tokenizer
import scallama.vision.{ImageInput, PixtralInside, PixtralVision}
import java.nio.file.Path
import scala.util.Try

/** What a model is for, as far as its file says without its weights being read. */
enum ModelKind(val word: String):
  /** It writes text: `run` and `serve`. */
  case Text extends ModelKind("text")

  /** It makes a vector of a text: `embed`. */
  case Embedding extends ModelKind("embedding")

  /** It answers questions about a state: `decide`. */
  case Decision extends ModelKind("decision")

  /** A kind of model this engine does not run. */
  case Unsupported(architecture: String) extends ModelKind(s"not supported ($architecture)")

  /** The file is not one this engine reads. */
  case Unreadable extends ModelKind("not a GGUF file")

/** A model in the store, with what its files say about it.
  *
  * @param support whether it was tried (`TestedModels`), if its file could be read
  */
final case class ListedModel(model: StoredModel, kind: ModelKind, images: Boolean, audio: Boolean, support: Option[Support] = None):
  /** The kind and any image or audio input the model takes, as one string for a listing. */
  def described: String =
    (Seq(kind.word) ++ Option.when(images)("images") ++ Option.when(audio)("audio")).mkString(", ")

  /** Whether the model was tried, its family is run but this model was not tried, or the engine does not run it. */
  def state: String = kind match
    case _: ModelKind.Unsupported | ModelKind.Unreadable => "not supported"
    case _                                               => support.fold("not supported")(_.word)

/** `scallama list`: the models that a name finds, with their size, their kind and whether they were tried. */
object ListCommand:
  /** What to say where there is nothing to list. */
  val Empty: String =
    "No model was found in a local store. Get one with `scallama pull qwen3.5:4b`, or give `scallama run` the path of a GGUF file."

  def run(json: Boolean): Unit =
    val listing = ModelStore.listing
    listing.unreadable.foreach(Console.err.println)
    val models = listing.models.map(described)
    println(if json then ujson.write(this.json(models), indent = 2) else text(models))

  /** Reads what a model's files say of themselves; their lists and their weights are not read. */
  def described(model: StoredModel): ListedModel =
    def summary(path: Path) = Try(GgufFile.summary(path)).toOption
    summary(model.weights).fold(ListedModel(model, ModelKind.Unreadable, images = false, audio = false)) { own =>
      Description(model, own, model.projector.flatMap(summary).getOrElse(own)).listed
    }

  /** What the summaries of a model's files say about it.
    *
    * @param own   the summary of the model file
    * @param media the summary of the file with the encoders: the projector's, or the model's own
    */
  private final class Description(model: StoredModel, own: GgufSummary, media: GgufSummary):
    private val architecture = own.string("general.architecture").getOrElse("unknown")
    private val parsed       = Architecture.parse(architecture)
    private val fileType     = own.string("general.type").getOrElse("model")
    private val tokenizer    = own.string("tokenizer.ggml.pre").getOrElse("default")
    private val pool         = own.number(s"$architecture.pooling_type").flatMap(code => Pooling.parse(code.toInt))
    private val decision     = own.string(s"$architecture.decision.type")
    private val prediction   = LightningConfig.hasPrediction(own)

    private def is(family: Architecture): Boolean = parsed.contains(family)

    // What `ImageInput.open` asks of an encoder inside a model file.
    private val encoderInside =
      own.number(s"$architecture.vision.block_count").exists(_ > 0) &&
        own.tensors(if is(Architecture.Mistral3) then PixtralInside.Merger else "v.merger.linear_fc1.weight")

    /** Why the engine does not run the model, as the listing names it. */
    private def unsupported: Option[String] =
      // The engine does not load a family it has no pass for, and it does not load a
      // decision head of a kind it does not know either.
      if !parsed.exists(_.runnable) then Some(architecture)
      else if invalidPrediction then Some(s"$architecture, MTP")
      else if loadsAlone && !encoderFits then Some(s"$architecture, vision")
      else if loadsAlone && fileType != "model" then Some(s"$architecture, $fileType")
      // The first EmbeddingGemma calls itself Gemma 3, and `ModelConfig` refuses it.
      else if is(Architecture.Gemma3) && own.values.get("gemma3.attention.causal").contains(MetaValue.Bool(false)) then Some("gemma3, embedding")
      else if !own.string("tokenizer.ggml.model").forall(Tokenizer.splits(_, tokenizer)) then Some(s"$architecture, tokenizer $tokenizer")
      else if decision.exists(DecisionKind.parse(_).isEmpty) then Some(s"$architecture, decision head")
      else if decision.isEmpty && parsed.exists(_.textEncoder) && !pool.exists(p => p == Pooling.First || p == Pooling.Mean) then Some(architecture)
      else None

    private def invalidPrediction: Boolean =
      val key = s"$architecture.nextn_predict_layers"
      is(Architecture.NemotronHMoe) && !prediction &&
        (own.values.get(key).exists(_ != MetaValue.Num(0)) || own.lists.contains(key) ||
          own.tensors.exists(name => name.contains(".nextn.") || name.startsWith("nextn.")))

    /** Families that load with one kind of file next to them, or with none. */
    private def loadsAlone: Boolean = parsed.exists(_.pixtral) || is(Architecture.NemotronHMoe)

    private def encoderFits: Boolean =
      if is(Architecture.NemotronHMoe) then model.projector.isEmpty && !own.tensors.exists(_.startsWith("v."))
      else (model.projector.isEmpty || projectorFits) && (!own.tensors.exists(_.startsWith("v.blk.")) || encoderInside)

    /** Pixtral loads only with the projector of its own width. NemoChonk's files state that width. The published
      * files of Mistral 3 name another width there, and the engine compares the tensors at load.
      */
    private def projectorFits: Boolean =
      def sameWidth = media.number("clip.vision.projection_dim").exists(own.number("nemochonk.embedding_length").contains(_))
      media.string("clip.projector_type").contains(PixtralVision.Kind) && media.tensors(PixtralVision.Break) &&
        (!is(Architecture.NemoChonk) || sameWidth)

    private def kind: ModelKind =
      unsupported.map(ModelKind.Unsupported(_)).getOrElse {
        if decision.isDefined then ModelKind.Decision
        else if pool.isDefined then ModelKind.Embedding
        else ModelKind.Text
      }

    // The encoders are in the file a model comes with, or in its own.
    private def sees: Boolean =
      media.string("clip.vision.projector_type").orElse(media.string("clip.projector_type")).exists(ImageInput.kinds(architecture)) || encoderInside
    private def hears: Boolean = media.string("clip.audio.projector_type").exists(AudioInput.Kinds)

    def listed: ListedModel =
      val what = kind
      val support = what match
        case _: ModelKind.Unsupported if is(Architecture.NemotronHMoe) => Support.Unsupported(architecture)
        case _ => Support.of(Some(model.name), own)
      // A text is all that `embed` takes.
      val takes = what == ModelKind.Text || what == ModelKind.Decision
      ListedModel(model, what, images = takes && sees, audio = takes && hears, Some(support))

  /** A line of the listing. */
  private final case class Row(name: String, size: String, kind: String, state: String)

  /** One line for each model, in columns, or the sentence that says how to get one. */
  def text(models: Seq[ListedModel]): String =
    if models.isEmpty then Empty
    else
      val rows  = Row("NAME", "SIZE", "KIND", "STATE") +: models.map(m => Row(m.model.name, size(m.model.bytes), m.described, m.state))
      val name  = rows.map(_.name.length).max
      val bytes = rows.map(_.size.length).max
      val kind  = rows.map(_.kind.length).max
      rows.map(r => s"${r.name.padTo(name, ' ')}  ${" " * (bytes - r.size.length)}${r.size}  ${r.kind.padTo(kind, ' ')}  ${r.state}").mkString("\n")

  def json(models: Seq[ListedModel]): ujson.Value =
    ujson.Arr.from(models.map { m =>
      val verified = m.support.collect { case Support.Tested(tried) => tried.verified.toSeq.sortBy(_.ordinal).map(_.word) }.getOrElse(Nil)
      ujson.Obj(
        "name"     -> m.model.name,
        "bytes"    -> ujson.Num(m.model.bytes.toDouble),
        "kind"     -> m.kind.word,
        "images"   -> m.images,
        "audio"    -> m.audio,
        "state"    -> m.state,
        "verified" -> verified,
        "file"     -> m.model.weights.toString,
      )
    })

  /** A size as a store's listing gives it, in decimal units of a thousand. */
  def size(bytes: Long): String =
    if bytes >= 1000000000L then f"${bytes / 1e9}%.1f GB" else f"${Math.max(1L, Math.round(bytes / 1e6))}%d MB"
