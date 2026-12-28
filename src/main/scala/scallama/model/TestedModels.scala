package scallama.model

import scallama.gguf.GgufSummary

/** What was checked of a model that was tried, as `docs/models.md` and `docs/tested.md` say it. */
enum Verified(val word: String):
  /** It writes what another engine writes for the same input. */
  case Text extends Verified("text")

  /** A tool is called (`tools/measure/verify.sh`). */
  case Tools extends Verified("tools")

  /** It reasons before it answers, and the reasoning is told from the answer. */
  case Reasoning extends Verified("reasoning")
  case Images extends Verified("images")
  case Sound extends Verified("sound")
  case Video extends Verified("video")

  /** It answers aloud. */
  case Speech extends Verified("speech")

  /** The vectors of an embedding model agree with another engine's. */
  case Vectors extends Verified("vectors")

  /** The probabilities of a decision model agree with another engine's. */
  case Decisions extends Verified("decisions")

/** What a model's file calls the model: `general.basename`, or `general.name` where the first
  * is missing, and `general.size_label` (empty where the file has none).
  */
final case class HeaderName(label: String, size: String):
  def same(other: HeaderName): Boolean = label.equalsIgnoreCase(other.label) && size.equalsIgnoreCase(other.size)

/** The model and the tag by which Ollama's library names it. */
final case class LibraryName(model: String, tag: String)

/** What a model is known by.
  *
  * @param family  the architecture its file names
  * @param library the model and tag by which Ollama's library names it, where the model was
  *                found by such a name. A file given by its path, a model of someone's
  *                namespace and one from Hugging Face have none
  * @param header  what the file calls the model, where the file gives one
  */
final case class Identity(family: String, library: Option[LibraryName], header: Option[HeaderName])

object Identity:
  private val Library = "manifests/registry.ollama.ai/library/"

  /** @param name the name by which the model was found in a store, if it was found by such a name */
  def of(name: Option[String], file: GgufSummary): Identity =
    val library = name.map(ModelStore.manifest).filter(_.startsWith(Library)).map(_.drop(Library.length).split('/')).collect { case Array(model, tag) => LibraryName(model, tag) }
    val header  = file.string("general.basename").orElse(file.string("general.name")).map(HeaderName(_, file.string("general.size_label").getOrElse("")))
    Identity(file.string("general.architecture").getOrElse("unknown"), library, header)

/** A model that was tried.
  *
  * @param name     the model and its tag in Ollama's library
  * @param header   what the file that was tried calls the model; none where the file says
  *                 nothing that tells it apart from another (no name at all, or the name
  *                 `Source`)
  * @param verified what was checked of it
  */
final case class TestedModel(name: String, family: Architecture, header: Option[HeaderName], verified: Set[Verified]):
  private val model = name.takeWhile(_ != ':')
  private val tag   = name.drop(model.length + 1)

  /** Whether `identity` is this model. It must be of the same family, and either named like
    * this one in Ollama's library (the tag, or the tag plus what Ollama adds for another
    * quantization, as in `0.6b-q8_0`) or called the same by its file.
    */
  def matches(identity: Identity): Boolean =
    identity.family == family.id && (
      identity.library.exists(name => name.model == model && (name.tag == tag || name.tag.startsWith(s"$tag-"))) ||
        header.exists(own => identity.header.exists(own.same))
    )

/** The models the engine was tried with: the list that counts. `docs/models.md` says in
  * words what is in the list, and `TestedModelsSuite` checks that the two agree. A model is
  * put here when it was run and compared; nothing is here because it ought to work.
  *
  * A model is known by its family and by a name: Ollama's, where it was found by one, or the
  * name in its file. Neither says the quantization, so another quantization of a model that
  * was tried counts as tried. A fine-tune that kept the name and the size label of its base
  * cannot be told from the base. A file given by its path whose header names nothing (some
  * of Ollama's own files) is not recognized, and the engine says it is not on the list.
  */
object TestedModels:
  import Architecture.*
  import Verified.*

  private def tried(name: String, family: Architecture, header: Option[(String, String)], verified: Verified*): TestedModel =
    TestedModel(name, family, header.map(HeaderName(_, _)), verified.toSet)

  private val Seeing  = Seq(Text, Images, Video)
  private val Sensing = Seq(Text, Images, Sound, Video)

  val all: Seq[TestedModel] = Seq(
    tried("gpt-oss:20b", GptOss, None, Text, Reasoning, Tools),
    tried("qwen3:0.6b", Qwen3, Some("Qwen3" -> "0.6B"), Text),
    tried("qwen3:1.7b", Qwen3, Some("Qwen3" -> "1.7B"), Text),
    tried("qwen3:14b", Qwen3, Some("Qwen3" -> "14B"), Text, Tools),
    tried("qwen3:30b", Qwen3Moe, Some("Qwen3" -> "30B-A3B"), Text),
    tried("qwen3-coder:30b", Qwen3Moe, Some("Qwen3-Coder" -> "30B-A3B"), Text, Tools),
    tried("qwen3-vl:4b", Qwen3Vl, None, Seeing*),
    tried("qwen3-vl:8b", Qwen3Vl, None, Seeing*),
    tried("qwen2.5:3b", Qwen2, Some("Qwen2.5" -> "3B"), Text),
    tried("qwen2.5-coder:7b", Qwen2, Some("Qwen2.5-Coder" -> "7B"), Text),
    tried("deepseek-r1:1.5b", Qwen2, Some("DeepSeek-R1-Distill-Qwen" -> "1.5B"), Text, Reasoning),
    tried("deepseek-r1:8b", Qwen3, Some("DeepSeek-R1-0528-Qwen3" -> "8B"), Text, Reasoning),
    tried("llama3.2:1b", Llama, Some("Llama-3.2" -> "1B"), Text, Tools),
    tried("llama3.2:3b", Llama, Some("Llama-3.2" -> "3B"), Text),
    tried("llama3.1:8b", Llama, Some("Meta-Llama-3.1" -> "8B"), Text, Tools),
    tried("smollm2:1.7b", Llama, Some("smollm2" -> "1.7B"), Text),
    tried("mistral:7b", Llama, Some("Mistral-7B-Instruct-v0.3" -> ""), Text),
    tried("mistral-nemo:12b", Llama, Some("Mistral-Nemo" -> "12B"), Text),
    tried("ministral-3:3b", Mistral3, Some("Ministral" -> "3B"), Text, Tools, Images),
    tried("ministral-3:8b", Mistral3, Some("Ministral" -> "8B"), Text, Reasoning, Tools, Images),
    tried("ministral-3:14b", Mistral3, Some("Ministral" -> "14B"), Text, Reasoning, Tools, Images),
    tried("devstral-small-2:24b", Mistral3, None, Text, Tools, Images),
    tried("mistral-small3.2:24b", Mistral3, None, Tools, Images), // its text was compared with no other engine's
    tried("phi3:mini", Phi3, Some("Phi-3" -> "mini"), Text),
    tried("phi4-mini:latest", Phi3, Some("Phi-4" -> "mini"), Text),
    tried("phi4:latest", Phi3, Some("phi" -> "15B"), Text),
    tried("granite3.3:2b", Granite, Some("granite-3.3" -> "2B"), Text),
    tried("granite4.2:3b", Granite, Some("granite-4.2" -> "3B"), Text),
    tried("granite4.2:8b", Granite, Some("granite-4.2" -> "8B"), Text),
    tried("granite4.2:30b", Granite, Some("granite-4.2" -> "30B"), Text, Tools),
    tried("gemma2:2b", Gemma2, Some("gemma-2.0" -> "2B"), Text),
    tried("gemma2:9b", Gemma2, None, Text),
    tried("gemma3:1b", Gemma3, Some("google-gemma-3" -> "1B"), Text),
    tried("gemma3:4b", Gemma3, None, Text, Images),
    tried("gemma4:12b", Gemma4, None, Sensing*),
    tried("gemma4:e2b", Gemma4, None, Sensing*),
    tried("gemma4:e4b", Gemma4, None, Text, Tools),
    tried("gemma4:31b", Gemma4, None, Text, Tools, Images),
    tried("nemotron-3.5-bolt:e4b", Gemma4, Some("Nemotron 3.5 Bolt E4B" -> "7.5B"), Sensing*),
    tried("qwen3.5:0.8b", Qwen35, None, Text, Reasoning),
    tried("qwen3.5:latest", Qwen35, None, Text, Reasoning, Images, Video),
    tried("qwen3.5:4b", Qwen35, None, Text, Tools),
    tried("qwen3.6:35b", Qwen35Moe, None, Text, Reasoning, Tools, Images),
    tried("qwen3.8:27b", Qwen35, Some("Qwen3.8" -> "27B"), Text, Tools),
    tried("qwen4:35b-a3b", Qwen4, Some("Qwen4" -> "35B-A3B"), Text, Reasoning, Tools),
    tried("muse-glimmer-1.5:30b", MuseGlimmer, Some("Muse-Glimmer-1.5-30B" -> "28B"), Text, Images, Reasoning, Tools),
    tried("inkling-2-mini:latest", Inkling2Loop, Some("Inkling-2-Mini" -> "128x1.8B"), Text, Reasoning, Tools, Images),
    tried("mistral-5-nano:latest", NemoChonk, Some("NemoChonk-Nano-95B-A7B-Preview" -> "512x5.2B"), Text, Reasoning, Tools, Images),
    tried("lfm2.5:8b", Lfm2Moe, Some("Feb5E04Da4910Dd56D33F0Cd03747Ff298C1E801" -> "32x959M"), Text, Reasoning, Tools),
    tried("lfm2.5:24b", Lfm2Moe, Some("LFM2.5-24B-A2B" -> "64x1.4B"), Text, Reasoning, Tools),
    tried("nemotron-3.5-lightning:30b", NemotronHMoe, Some("NVIDIA-Nemotron-3.5-Lightning-30B-A3B" -> "128x2.4B"), Text, Reasoning, Tools),
    tried("ornith:9b", Qwen35, Some("Ornith-1.0" -> "9B"), Text),
    tried("ornith-1.5:9b", Qwen35, Some("Ornith-1.5-9B" -> "9.0B"), Text),
    tried("ornith-1.5:35b", Qwen35Moe, Some("Ornith-1.5-35B" -> "256x2.6B"), Text, Tools, Images),
    tried("bonsai-2:2b", Qwen35, Some("Ternary-Bonsai-2-2B" -> "2B"), Text),
    tried("bonsai-2.5:27b", Qwen35, Some("Ternary-Bonsai-2.5-27B" -> "27B"), Text, Tools),
    tried("mimo-v2.6:9b", Qwen35, Some("MiMo-V2.6-Distill-Qwen" -> "9B"), Text, Images),
    tried("lfm3:1.7b", Lfm3, Some("LFM3" -> "1.7B"), Text),
    tried("lfm3-vl:2b", Lfm3, Some("LFM3-VL" -> "2B"), Seeing*),
    tried("lfm3-omni:2b", Lfm3, Some("LFM3-Omni" -> "2B"), (Sensing :+ Speech)*),
    tried("lfm3-audio:2b", Lfm3, Some("LFM3-Audio" -> "2B"), Text, Sound, Speech),
    tried("qwen3-embedding:0.6b", Qwen3, Some("qwen3-embedding" -> "0.6B"), Vectors),
    tried("all-minilm:latest", Bert, Some("all-MiniLM-L6-v2" -> ""), Vectors),
    tried("mxbai-embed-large:latest", Bert, Some("mxbai-embed-large-v1" -> ""), Vectors),
    tried("bge-m3:latest", Bert, None, Vectors),
    tried("nomic-embed-text:latest", NomicBert, Some("nomic-embed-text-v1.5" -> ""), Vectors),
    tried("embeddinggemma-2:740m", GemmaEmbedding2, Some("embeddinggemma" -> "271M"), Vectors),
    tried("kev:0.8b-q8_0", Qwen35, Some("kev" -> "0.8B"), Decisions),
    tried("tev1:0.8b", Qwen35, Some("tev1" -> "0.8B"), Decisions),
    tried("tev1:4b", Qwen35, Some("tev1" -> "4B"), Decisions),
    tried("nimble:9b", Qwen35, Some("nimble" -> "9.0B"), Decisions),
    tried("d3:2b", Qwen35, Some("D3 Nano" -> "2.4B"), Decisions),
    tried("d1:3b", Lfm2, Some("d1" -> "3B"), Decisions),
    tried("d1-omni:600m", Lfm2, Some("d1-omni" -> "600M"), Decisions, Images, Sound),
    tried("clef-flash:9b", Clef, Some("Clef-Flash" -> "9.1B"), Decisions),
  )

  /** The model on the list that matches `identity`, if there is one. */
  def find(identity: Identity): Option[TestedModel] = all.find(_.matches(identity))
