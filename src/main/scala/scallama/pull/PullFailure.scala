package scallama.pull

import java.nio.file.Path

/** Why a model was not fetched. Each is one plain sentence with what to try. */
sealed trait PullFailure:
  import PullFailure.*

  /** Whether trying again at once may help: network or registry trouble, not a definite answer. */
  def passing: Boolean = this match
    case BrokenOff(_) | TimedOut(_) => true
    case Registry(_, status)        => status >= 500 || status == 429
    case _                          => false

  def message: String = this match
    case NotAName(ref) =>
      s"'$ref' is not a name scallama pull takes: it takes Ollama's names (qwen3.5:4b, namespace/model:tag) and Hugging Face's (hf.co/OWNER/REPO, hf.co/OWNER/REPO:Q4_K_M)."
    case NotThere(name) if name.origin == Origin.HuggingFace =>
      s"Hugging Face has no public repository '${name.repository}': check the name at https://huggingface.co/models (a private or gated one is not fetched)."
    case NotThere(name) =>
      s"Ollama's registry has no model '${name.ref}': check the name and its tag at https://ollama.com/library."
    case NoQuantization(name, there) =>
      val missing = name.tag.fold(s"no ${PullName.DefaultQuantization} file, which is taken where none is named")(tag => s"no file of the quantization '$tag'")
      val base    = name.ref.stripSuffix(name.tag.fold("")(":" + _))
      // The one to name as an example: a middle one where there is one.
      val example = Seq("Q4", "Q5", "Q6", "Q8").flatMap(size => there.find(_.startsWith(size))).headOption.orElse(there.headOption)
      example.fold(s"${name.repository} on Hugging Face has $missing: name one of those its page lists (${name.page}), as in scallama pull $base:Q8_0.")(first =>
        s"${name.repository} on Hugging Face has $missing. It has ${there.mkString(", ")}: name one, as in scallama pull $base:$first.")
    case InvalidParts(name, why) => s"${name.ref} could not be pulled. $why."
    case BadHeader(why) => s"The files do not form a split GGUF. $why."
    case InParts(name) =>
      s"${name.ref} is split into several files, which Hugging Face does not give out to a pull. Download all of its parts from ${name.page} into one folder, then give the first: scallama run FOLDER/…-00001-of-0000N.gguf."
    case Refused(name, said) => s"Hugging Face does not give ${name.repository} out as a model, and says: \"$said\""
    case NoNetwork(host) =>
      s"$host was not reached: this machine has no network, or none that leads there. Check the connection, then run the command again."
    case TimedOut(host) => s"$host did not answer in time. Run the command again: what was fetched is kept, and it goes on from there."
    case Registry(host, status) =>
      s"$host answered with an error of its own ($status)." +
        (if passing then " Run the command again in a while: what was fetched is kept, and it goes on from there."
         else " Trying again will not change it: check the name, and that the model is given out to everyone.")
    case BrokenOff(host) =>
      s"The connection to $host kept breaking off. Run the command again: what was fetched is kept, and it goes on from there."
    case WrongDigest(digest) =>
      s"A file that was fetched is not what its digest says (${digest.text}), and was removed. Run the command again; if it happens twice, the registry's copy is damaged."
    case WeightLayers(name, 0) =>
      s"${name.ref} lists no file of weights, so there is nothing in it to run: it is not a model that scallama can load."
    case WeightLayers(name, count) =>
      s"${name.ref} lists $count files of weights where a model has one, and scallama could not tell which to load: nothing was written for it."
    case NoFile(name, digest) =>
      s"${name.origin.host} lists a file of ${name.ref} that it does not give out (${digest.text}): the model may be being replaced. Run the command again in a while."
    case TemplateTooLarge(name, bytes, limit) =>
      s"${name.ref} comes with a chat template of $bytes bytes, over the $limit-byte limit for a template: no file of it was fetched. Pull another tag or quantization, or report the manifest to ${name.origin.host}."
    case NotAManifest(host) => s"$host answered with something that is not a model's list of files. Run the command again in a while."
    case store @ NoStore(tried) =>
      // Each store is listed once: its path with the reason it gave, or its path alone where no
      // reason is known. A filesystem error may name its path itself, and the output line
      // already names the path.
      val stores =
        if store.failed.isEmpty then s" (${tried.mkString(", ")})"
        else
          val listed = store.failed.distinctBy(_.path).map { unusable =>
            val path   = unusable.path.toString
            val reason = unusable.why.stripPrefix(path).stripPrefix(":").trim
            if reason.isEmpty then path else s"$path ($reason)"
          }
          s": ${listed.mkString("; ")}"
      s"None of the model stores can be written$stores. Set OLLAMA_MODELS to a folder of yours, and run the command again."
    case NotWritten(path, why) =>
      s"$path could not be written ($why). Make room or look at the folder's permissions, then run the command again: what was fetched is kept."

object PullFailure:
  /** What was given is not a model's name. */
  case class NotAName(ref: String) extends PullFailure

  /** The registry has no such model, or none that it gives to everyone. */
  case class NotThere(name: PullName) extends PullFailure

  /** A repository of Hugging Face without the quantization asked for; `there` are those it has. */
  case class NoQuantization(name: PullName, there: Seq[String]) extends PullFailure

  /** The quantization asked for is a split GGUF, or the repository has no other quantization. */
  case class InParts(name: PullName) extends PullFailure
  case class InvalidParts(name: PullName, why: String) extends PullFailure
  case class BadHeader(why: String) extends PullFailure

  /** Hugging Face does not give the repository out as a model, in its own words. */
  case class Refused(name: PullName, said: String) extends PullFailure

  case class NoNetwork(host: String) extends PullFailure
  case class TimedOut(host: String) extends PullFailure

  /** The registry answered with an error of its own. */
  case class Registry(host: String, status: Int) extends PullFailure

  /** The connection ended in the middle of an answer. */
  case class BrokenOff(host: String) extends PullFailure

  /** What was fetched is not what its digest names. */
  case class WrongDigest(digest: Digest) extends PullFailure

  /** The registry's answer is not a manifest. */
  case class NotAManifest(host: String) extends PullFailure

  /** The manifest names `count` files of weights, where a model has one: `run` could not tell which to load. */
  case class WeightLayers(name: PullName, count: Int) extends PullFailure

  /** The registry lists a file that it does not give out. */
  case class NoFile(name: PullName, digest: Digest) extends PullFailure

  /** A template layer larger than a chat template may be. */
  case class TemplateTooLarge(name: PullName, bytes: Long, limit: Long) extends PullFailure

  /** None of the stores can be written, each with the reason it gave where a reason was
    * found.
    *
    * `NoStore(tried)` makes one with no reasons. `unapply` returns `tried`, so
    * `case NoStore(tried)` matches on the stores that were tried.
    */
  final class NoStore(val tried: Seq[Path], val failed: Seq[UnusableStore]) extends PullFailure:
    override def equals(other: Any): Boolean = other match
      case that: NoStore => that.tried == tried && that.failed == failed
      case _             => false
    override def hashCode(): Int = (tried, failed).hashCode()
    override def toString: String = s"NoStore(${tried.mkString(", ")})"

  object NoStore:
    def apply(tried: Seq[Path]): NoStore = new NoStore(tried, Nil)
    def apply(tried: Seq[Path], failed: Seq[UnusableStore]): NoStore = new NoStore(tried, failed)
    def unapply(store: NoStore): Some[Seq[Path]] = Some(store.tried)

  case class NotWritten(path: Path, why: String) extends PullFailure
