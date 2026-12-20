package scallama.pull

import scala.util.Try

/** What Hugging Face's own interface says of a repository, beside the files its registry gives out. */
object Hub:
  /** Where it describes the repository `OWNER/REPO`. */
  def card(repository: String): String = s"https://huggingface.co/api/models/$repository"

  /** A quantization in a file's name: Q4_K_M, IQ3_M, Q8_0, F16, BF16. */
  private val Quantization = "(?i)(?<![A-Za-z0-9])(I?Q[0-9]+(?:_(?:K|[01]|NL|XXS|XS|XL|S|M|L)){0,2}|BF16|F16|F32)(?![A-Za-z0-9])".r

  /** The quantizations the repository's GGUF files carry in their names, each once. */
  def quantizations(card: ujson.Value): Seq[String] =
    Try(card("siblings").arr.toSeq).getOrElse(Nil).flatMap(entry => Try(entry("rfilename").str).toOption)
      .filter(_.toLowerCase.endsWith(".gguf"))
      .flatMap(file => Quantization.findAllIn(file).toSeq.lastOption)
      .map(_.toUpperCase)
      .distinct
      .sorted

  /** What it names the repository's licence as: `apache-2.0`, `mit`. */
  def licence(card: ujson.Value): Option[String] =
    Try(card("cardData")("license").str).toOption
      .orElse(Try(card("tags").arr.toSeq.map(_.str).collectFirst { case s"license:$id" => id }).toOption.flatten)
      .map(plain)
      .filter(_.nonEmpty)

  /** Text from elsewhere as one short line a terminal can show: nothing that moves the
    * cursor or changes the screen, and no more than a line's length.
    */
  def plain(text: String): String = text.filter(c => !c.isControl).trim.replaceAll("\\s+", " ").take(120)
