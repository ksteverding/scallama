package scallama.pull

import scallama.model.ModelStore

/** Where a model is fetched from. It holds the name shown to the user and the registry's address. */
enum Origin(val said: String, val registry: String):
  /** Ollama's public registry, where Ollama's model names lead. */
  case Ollama extends Origin("Ollama's registry", "https://registry.ollama.ai")

  /** Hugging Face. It serves a GGUF repository with the same protocol under `/v2`.
    * The `hf.co` address only leads on to it.
    */
  case HuggingFace extends Origin("Hugging Face", "https://huggingface.co")

  /** The registry's host, as a failure message names it. */
  def host: String = registry.stripPrefix("https://")

/** A model to fetch.
  *
  * @param ref        the name that `run` takes afterwards, and that the store keeps
  * @param origin     where it is fetched from
  * @param repository the model's path in the registry: `library/qwen3`, `OWNER/REPO`
  * @param tag        the tag or the quantization, when one was named
  */
final case class PullName(ref: String, origin: Origin, repository: String, tag: Option[String]):
  /** The tag asked of the registry when the user named none. For Ollama it is `latest`.
    * For Hugging Face it is the quantization that Hugging Face's own `latest` takes, when a
    * repository has it. So a repository without that quantization is reported as missing,
    * not answered with whatever is there.
    */
  def asked: String = tag.getOrElse(if origin == Origin.HuggingFace then PullName.DefaultQuantization else "latest")

  def manifestUrl: String             = s"${origin.registry}/v2/$repository/manifests/$asked"
  def blobUrl(digest: Digest): String = s"${origin.registry}/v2/$repository/blobs/${digest.text}"

  /** Where the store keeps the model's manifest under its root, as Ollama does. */
  def place: String = ModelStore.manifest(ref)

  /** The web page a person reads about the model. */
  def page: String = origin match
    case Origin.HuggingFace => s"https://huggingface.co/$repository"
    case Origin.Ollama      => s"https://ollama.com/$repository"

object PullName:
  val DefaultQuantization = "Q4_K_M"

  /** A part of a name. It becomes a folder of the store and a part of an address. So it holds
    * only letters, digits, dots, dashes and underscores, and begins with a letter or a digit.
    */
  private val Part = "[A-Za-z0-9][A-Za-z0-9._-]*".r

  private val Hubs = Set("hf.co", "huggingface.co")

  /** The model that `ref` names. `model`, `namespace/model` and `registry.ollama.ai/…` are
    * Ollama's. `hf.co/OWNER/REPO` and `huggingface.co/OWNER/REPO` are Hugging Face's. Each
    * may have `:tag` or not. An `https://` in front, as in an address pasted
    * from a browser, is dropped.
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
