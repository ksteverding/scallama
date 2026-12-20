package scallama.pull

import scallama.model.ModelStore

/** Where a model is fetched from: what a user is told of it, and where it answers. */
enum Origin(val said: String, val registry: String):
  /** Ollama's public registry, which its names lead to. */
  case Ollama extends Origin("Ollama's registry", "https://registry.ollama.ai")

  /** Hugging Face, which gives a GGUF repository out in the same protocol under `/v2`
    * (`hf.co` only leads on to it).
    */
  case HuggingFace extends Origin("Hugging Face", "https://huggingface.co")

  /** The host of the registry, as a failure names it. */
  def host: String = registry.stripPrefix("https://")

/** A model to fetch.
  *
  * @param ref        the name as `run` takes it afterwards, and as the store keeps it
  * @param origin     where it is fetched from
  * @param repository the model's place in the registry: `library/qwen3`, `OWNER/REPO`
  * @param tag        the tag or the quantization, where one was named
  */
final case class PullName(ref: String, origin: Origin, repository: String, tag: Option[String]):
  /** The tag asked of the registry where none was named: Ollama's `latest`; of Hugging
    * Face the quantization its own `latest` takes where a repository has it, so that a
    * repository without it is said and not answered with whatever is there.
    */
  def asked: String = tag.getOrElse(if origin == Origin.HuggingFace then PullName.DefaultQuantization else "latest")

  def manifestUrl: String             = s"${origin.registry}/v2/$repository/manifests/$asked"
  def blobUrl(digest: Digest): String = s"${origin.registry}/v2/$repository/blobs/${digest.text}"

  /** Where the store keeps the model's manifest, below the store: where Ollama keeps it. */
  def place: String = ModelStore.manifest(ref)

  /** The page a person reads of the model. */
  def page: String = origin match
    case Origin.HuggingFace => s"https://huggingface.co/$repository"
    case Origin.Ollama      => s"https://ollama.com/$repository"

object PullName:
  val DefaultQuantization = "Q4_K_M"

  /** A part of a name: it becomes a folder of the store and a part of an address, so it is
    * letters, digits, dots, dashes and underscores, and does not begin with a dot.
    */
  private val Part = "[A-Za-z0-9][A-Za-z0-9._-]*".r

  private val Hubs = Set("hf.co", "huggingface.co")

  /** The model `ref` names: `model`, `namespace/model` and `registry.ollama.ai/…` are
    * Ollama's, `hf.co/OWNER/REPO` and `huggingface.co/OWNER/REPO` are Hugging Face's, each
    * with `:tag` or without. An address pasted from a browser is taken without its scheme.
    */
  def parse(ref: String): Either[PullFailure, PullName] =
    val plain       = ref.stripPrefix("https://")
    val colon       = plain.indexOf(':', plain.lastIndexOf('/') + 1)
    val (name, tag) = if colon >= 0 then (plain.take(colon), Some(plain.drop(colon + 1))) else (plain, None)
    val parts       = name.split("/", -1).toList
    val model = parts match
      case hub :: owner :: repo :: Nil if Hubs(hub)                 => Some(Origin.HuggingFace -> s"$owner/$repo")
      case "registry.ollama.ai" :: namespace :: model :: Nil        => Some(Origin.Ollama -> s"$namespace/$model")
      case namespace :: model :: Nil if !Hubs(namespace)            => Some(Origin.Ollama -> s"$namespace/$model")
      case model :: Nil                                             => Some(Origin.Ollama -> s"library/$model")
      case _                                                        => None
    model
      .filter(_ => (parts ++ tag).forall(Part.matches))
      .map((origin, repository) => PullName(plain, origin, repository, tag))
      .toRight(PullFailure.NotAName(ref))
