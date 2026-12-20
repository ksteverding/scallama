package scallama.tokenizer

/** The tokenizer may recognize control spellings only in the template's own characters. */
enum PromptPart(val content: String):
  case Template(value: String) extends PromptPart(value)
  case Caller(value: String) extends PromptPart(value)
  case MediaSlot extends PromptPart(Message.MediaMark)

final case class PromptText(parts: Vector[PromptPart]):
  def text: String = parts.iterator.map(_.content).mkString
  def isEmpty: Boolean = parts.isEmpty
  def nonEmpty: Boolean = parts.nonEmpty
  def ++(other: PromptText): PromptText = PromptText(parts ++ other.parts)

  private[tokenizer] def slice(from: Int, until: Int): PromptText =
    val starts = parts.scanLeft(0)(_ + _.content.length)
    PromptText(parts.zip(starts).collect {
      case (part, at) if at < until && at + part.content.length > from =>
        def kept = part.content.slice((from - at).max(0), until - at)
        part match
          case _: PromptPart.Template => PromptPart.Template(kept)
          case _: PromptPart.Caller   => PromptPart.Caller(kept)
          case PromptPart.MediaSlot   => PromptPart.MediaSlot
    })

  private[tokenizer] def trimmed: PromptText =
    val value = text
    slice(value.indexWhere(_ > ' '), value.lastIndexWhere(_ > ' ') + 1)

  /** One stretch of words on each side of an image or recording, including empty stretches. */
  def aroundMedia: Seq[PromptText] =
    val spans = Vector.newBuilder[PromptText]
    val words = Vector.newBuilder[PromptPart]
    parts.foreach {
      case PromptPart.MediaSlot =>
        spans += PromptText(words.result())
        words.clear()
      case part => words += part
    }
    (spans += PromptText(words.result())).result()

object PromptText:
  val empty: PromptText = PromptText(Vector.empty)
  def template(text: String): PromptText = if text.isEmpty then empty else PromptText(Vector(PromptPart.Template(text)))
  def caller(text: String): PromptText = if text.isEmpty then empty else PromptText(Vector(PromptPart.Caller(text)))

  extension (texts: IterableOnce[PromptText])
    def joined(separator: String = ""): PromptText =
      PromptText(texts.iterator.zipWithIndex.flatMap { (part, i) =>
        if i == 0 || separator.isEmpty then part.parts else PromptPart.Template(separator) +: part.parts
      }.toVector)

  extension (context: StringContext)
    /** Literal fragments belong to the template. Interpolated strings belong to the caller.
      * A nested rendering carries its own parts through the interpolation.
      */
    def pt(values: (String | PromptText)*): PromptText =
      val out = PromptBuilder()
      out ++= StringContext.processEscapes(context.parts.head)
      values.lazyZip(context.parts.tail).foreach { (value, after) =>
        value match
          case text: String     => out.call(text)
          case part: PromptText => out.add(part)
        out ++= StringContext.processEscapes(after)
      }
      out.text

final class PromptBuilder:
  private val parts = Vector.newBuilder[PromptPart]

  def ++=(text: String): this.type =
    if text.nonEmpty then parts += PromptPart.Template(text)
    this

  def call(text: String): this.type =
    if text.nonEmpty then parts += PromptPart.Caller(text)
    this

  def add(text: PromptText): this.type =
    parts ++= text.parts
    this

  def text: PromptText = PromptText(parts.result())
