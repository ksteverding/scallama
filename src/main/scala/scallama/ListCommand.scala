package scallama

import scallama.audio.AudioInput
import scallama.gguf.{GgufFile, MetaValue}
import scallama.model.{Architecture, DecisionKind, ModelStore, Pooling, StoredModel}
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
  def described: String = (Seq(kind.word) ++ Option.when(images)("images") ++ Option.when(audio)("audio")).mkString(", ")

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
      val architecture = own.string("general.architecture").getOrElse("unknown")
      val parsed       = Architecture.parse(architecture)
      // Families that load with one kind of file next to them, or with none.
      val pixtral      = parsed.toOption.exists(_.pixtral) || parsed.contains(Architecture.NemotronHMoe)
      val fileType     = own.string("general.type").getOrElse("model")
      val pool         = own.number(s"$architecture.pooling_type").flatMap(code => Pooling.parse(code.toInt))
      val pre          = own.string("tokenizer.ggml.pre").getOrElse("default")
      val media        = model.projector.flatMap(summary).getOrElse(own)
      // Pixtral loads only with the projector of its own width. NemoChonk's files state that width.
      // The published files of Mistral 3 name another width there, and the engine compares the tensors at load.
      val stated       = !parsed.contains(Architecture.NemoChonk) || media.number("clip.vision.projection_dim").exists(n => own.number("nemochonk.embedding_length").contains(n))
      // What `ImageInput.open` asks of an encoder inside a model file.
      val inside       = own.number(s"$architecture.vision.block_count").exists(_ > 0) &&
        own.tensors(if parsed.contains(Architecture.Mistral3) then PixtralInside.Merger else "v.merger.linear_fc1.weight")
      val matched      = media.string("clip.projector_type").contains(PixtralVision.Kind) && media.tensors(PixtralVision.Break) && stated
      val kind =
        if parsed.isLeft then ModelKind.Unsupported(architecture)
        // The engine does not load a family it has no pass for, and it does not load a
        // decision head of a kind it does not know either.
        else if !parsed.toOption.get.runnable then ModelKind.Unsupported(architecture)
        // NemoChonk leaves a prediction block alone. `LightningConfig` refuses one.
        else if parsed.contains(Architecture.NemotronHMoe) && (own.number(s"$architecture.nextn_predict_layers").exists(_ != 0) || own.tensors.exists(_.contains(".nextn."))) then
          ModelKind.Unsupported(s"$architecture, MTP")
        else if pixtral && (model.projector.isDefined && !matched || own.tensors.exists(_.startsWith("v.blk.")) && !inside) then ModelKind.Unsupported(s"$architecture, vision")
        else if pixtral && fileType != "model" then ModelKind.Unsupported(s"$architecture, $fileType")
        // The first EmbeddingGemma calls itself Gemma 3, and `ModelConfig` refuses it.
        else if parsed.contains(Architecture.Gemma3) && own.values.get("gemma3.attention.causal").contains(MetaValue.Bool(false)) then ModelKind.Unsupported("gemma3, embedding")
        else if !own.string("tokenizer.ggml.model").forall(Tokenizer.splits(_, pre)) then ModelKind.Unsupported(s"$architecture, tokenizer $pre")
        else if own.string(s"$architecture.decision.type").exists(DecisionKind.parse(_).isEmpty) then ModelKind.Unsupported(s"$architecture, decision head")
        else if own.string(s"$architecture.decision.type").isDefined then ModelKind.Decision
        else if parsed.toOption.exists(_.textEncoder) && !pool.exists(p => p == Pooling.First || p == Pooling.Mean) then ModelKind.Unsupported(architecture)
        else if pool.isDefined then ModelKind.Embedding
        else ModelKind.Text
      // The encoders are in the file a model comes with, or in its own. A text is all that `embed` takes.
      val sees   = media.string("clip.vision.projector_type").orElse(media.string("clip.projector_type")).exists(ImageInput.kinds(architecture)) || inside
      val hears  = media.string("clip.audio.projector_type").exists(AudioInput.Kinds)
      val takes  = kind == ModelKind.Text || kind == ModelKind.Decision
      ListedModel(model, kind, images = takes && sees, audio = takes && hears, Some(Support.of(Some(model.name), own)))
    }

  /** One line for each model, in columns, or the sentence that says how to get one. */
  def text(models: Seq[ListedModel]): String =
    if models.isEmpty then Empty
    else
      val rows  = ("NAME", "SIZE", "KIND", "STATE") +: models.map(m => (m.model.name, size(m.model.bytes), m.described, m.state))
      val name  = rows.map(_._1.length).max
      val bytes = rows.map(_._2.length).max
      val kind  = rows.map(_._3.length).max
      rows.map((n, s, k, state) => s"${n.padTo(name, ' ')}  ${" " * (bytes - s.length)}$s  ${k.padTo(kind, ' ')}  $state").mkString("\n")

  def json(models: Seq[ListedModel]): ujson.Value =
    ujson.Arr.from(models.map { m =>
      ujson.Obj("name" -> m.model.name, "bytes" -> ujson.Num(m.model.bytes.toDouble), "kind" -> m.kind.word, "images" -> m.images, "audio" -> m.audio, "state" -> m.state,
        "verified" -> m.support.collect { case Support.Tested(tried) => tried.verified.toSeq.sortBy(_.ordinal).map(_.word) }.getOrElse(Nil), "file" -> m.model.weights.toString)
    })

  /** A size as a store's listing gives it, in decimal units of a thousand. */
  def size(bytes: Long): String =
    if bytes >= 1000000000L then f"${bytes / 1e9}%.1f GB" else f"${Math.max(1L, Math.round(bytes / 1e6))}%d MB"
