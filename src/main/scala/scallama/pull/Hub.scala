package scallama.pull

import scala.util.Try

/** What Hugging Face's own interface says about a repository, in addition to the files its
  * registry gives out.
  */
object Hub:
  /** The address where Hugging Face describes the repository `OWNER/REPO`. */
  def card(repository: String): String = s"https://huggingface.co/api/models/$repository"

  /** A quantization in a file's name: Q4_K_M, IQ3_M, Q8_0, F16, BF16. */
  private val Quantization = "(?i)(?<![A-Za-z0-9])(I?Q[0-9]+(?:_(?:K|[01]|NL|XXS|XS|XL|S|M|L)){0,2}|BF16|F16|F32)(?![A-Za-z0-9])".r

  /** The quantizations in the names of the repository's GGUF files, each once. */
  def quantizations(card: ujson.Value): Seq[String] =
    Try(card("siblings").arr.toSeq).getOrElse(Nil).flatMap(entry => Try(entry("rfilename").str).toOption)
      .filter(_.toLowerCase.endsWith(".gguf"))
      .flatMap(file => Quantization.findAllIn(file).toSeq.lastOption)
      .map(_.toUpperCase)
      .distinct
      .sorted

  /** The licence that the repository names: `apache-2.0`, `mit`. */
  def licence(card: ujson.Value): Option[String] =
    Try(card("cardData")("license").str).toOption
      .orElse(Try(card("tags").arr.toSeq.map(_.str).collectFirst { case s"license:$id" => id }).toOption.flatten)
      .map(plain)
      .filter(_.nonEmpty)

  /** Text from elsewhere made into one short line that a terminal can show. It contains
    * nothing that moves the cursor or changes the screen, and it is no longer than one line.
    */
  def plain(text: String): String = text.filter(c => !c.isControl).trim.replaceAll("\\s+", " ").take(120)
