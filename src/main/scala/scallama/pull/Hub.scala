package scallama.pull

import scallama.gguf.SplitParts
import java.util.Locale
import scala.util.Try

/** What Hugging Face's own interface says about a repository, in addition to the files its
  * registry gives out.
  */
object Hub:
  /** The address where Hugging Face describes the repository `OWNER/REPO`. */
  def card(repository: String): String = s"https://huggingface.co/api/models/$repository"

  private val Quantization = "(?i)(?<![a-z0-9])(?:UD-)?(?:I?Q[0-9]+(?:_(?:K|[01]|NL|XXS|XS|XL|S|M|L)){0,2}+|BF16|FP?16|FP?32|MXFP4|NVFP4)(?![a-z0-9])".r
  private val Numbered = """(?is)(.+)-([0-9]+)-of-([0-9]+)\.gguf""".r
  private val Companion = "(?i)(?<![a-z0-9])(?:mmproj|projector|draft|drafter|dflash|assistant|mtp)(?![a-z0-9])".r
  private val Projector = "(?i)(?<![a-z0-9])mmproj(?![a-z0-9])".r

  /** The GGUF files of a repository, each with its path. */
  private def ggufs(card: ujson.Value): Seq[(String, ujson.Value)] =
    for
      entry <- Try(card("siblings").arr.toSeq).getOrElse(Nil)
      path  <- Try(entry("rfilename").str).toOption
      if path.toLowerCase(Locale.ROOT).endsWith(".gguf")
    yield path -> entry

  /** The last quantization in a path belongs to the file, or to its folder where the file has none. */
  private def quantized(path: String): Option[String] =
    Quantization.findAllIn(path).toSeq.lastOption.map(_.toUpperCase(Locale.ROOT))

  private final case class Part(stem: String, no: String, count: String, entry: ujson.Value):
    def path: String = plain(entry("rfilename").str)

  private final case class Files(tag: String, whole: Boolean, parts: Seq[Part]):
    lazy val ordered: Either[String, Seq[ujson.Value]] =
      val starts = parts.distinctBy(_.stem)
      if parts.isEmpty then Left(s"$tag has only a whole file")
      else if starts.size > 1 then Left(s"$tag is ambiguous. Several sets match, including ${starts.take(2).map(_.path).mkString(" and ")}")
      else if parts.exists(p => p.no.length != 5 || p.count.length != 5) then Left(s"$tag needs five digits in each part number and count")
      else if parts.exists(_.count != parts.head.count) then Left(s"the parts of $tag disagree on the part count")
      else
        val count   = parts.head.count.toInt
        val numbers = parts.map(_.no.toInt)
        val listed  = numbers.toSet
        if count < 2 || numbers.head < 1 || numbers.last > count then Left(s"$tag has an invalid part number or count")
        else if listed.size != parts.size then Left(s"$tag has a duplicate part ${numbers.diff(numbers.distinct).head} of $count")
        else (1 to count).find(n => !listed(n)).map { n =>
          s"$tag is missing part $n of $count (${plain(parts.head.stem + SplitParts.ending(n, count))})"
        }.toLeft(parts.map(_.entry))

    def available: Boolean = whole || ordered.isRight
    def choice: String =
      if !whole then s"$tag (split)"
      else if ordered.isRight then s"$tag (whole and split)"
      else s"$tag (whole)"

  /** The models of a repository by quantization. The whole path up to the part number tells the
    * sets of parts apart, so files in different folders never mix.
    */
  private def files(card: ujson.Value): Seq[Files] =
    val entries = for
      (path, entry) <- ggufs(card)
      if Companion.findFirstIn(path).isEmpty
      label <- quantized(path)
      part = path match
        case Numbered(stem, no, count) => Some(Part(stem, no, count, entry))
        case _                         => None
    yield (if part.isDefined then label else label.stripPrefix("UD-")) -> part
    entries.groupMap(_._1)(_._2).toSeq.sortBy(_._1).map { (tag, found) =>
      Files(tag, found.contains(None), found.flatten.sortBy(p => p.stem -> p.no))
    }

  /** The quantizations as listed for a registry pull, without the UD prefix. */
  def quantizations(card: ujson.Value): Seq[String] =
    files(card).map(_.tag.stripPrefix("UD-")).distinct.sorted

  private[pull] def choices(card: ujson.Value): Seq[String] =
    val all = files(card)
    if all.exists(_.ordered.isRight) then all.filter(_.available).map(_.choice) else Nil

  /** A pull without a tag is listed under the name latest. */
  private[pull] def quantization(name: PullName): String =
    if name.asked == "latest" then PullName.DefaultQuantization else name.asked

  /** Choose only a complete set of the requested quantization, even if another is the only one there. */
  private[pull] def parts(name: PullName, card: ujson.Value): Either[PullFailure, Seq[ujson.Value]] =
    val all = files(card)
    val tag = quantization(name).toUpperCase(Locale.ROOT)
    lazy val others = all.filter(f => f.tag != tag && f.available)
    def choices = others.map(_.choice).mkString(", ")
    all.find(_.tag == tag) match
      case None if others.exists(_.ordered.isRight) =>
        Left(PullFailure.InvalidParts(name, s"there is no $tag file. Available quantizations include $choices. Try scallama pull ${name.ref.takeWhile(_ != ':')}:${others.head.tag}"))
      case None => Left(PullFailure.NoQuantization(name, others.map(_.tag)))
      case Some(found) => found.ordered.left.map { why =>
        val advice =
          if others.nonEmpty then s"Try another quantization ($choices)"
          else s"Check ${name.page} for a complete set and run its first file by path"
        PullFailure.InvalidParts(name, s"$why. $advice")
      }

  /** The image or sound encoder that comes with the quantization `tag`. The registry adds one to
    * a whole model by itself. Its answers for ten repositories in December 2026 all fit this order:
    * the encoder of the same quantization, then Q8_0, F16, BF16 and F32.
    */
  private[pull] def projector(tag: String, card: ujson.Value): Option[ujson.Value] =
    val order = Seq(tag.toUpperCase(Locale.ROOT).stripPrefix("UD-"), "Q8_0", "F16", "BF16", "F32")
    def rank(path: String) = quantized(path).map(order.indexOf).filter(_ >= 0).getOrElse(order.length)
    ggufs(card).filter((path, _) => Projector.findFirstIn(path).isDefined).minByOption((path, _) => rank(path) -> path).map(_._2)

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
