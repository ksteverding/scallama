package scallama.tokenizer

enum Role(val tag: String):
  case System    extends Role("system")
  /** Instructions from the application developer: Flint has a turn marker of its own;
    * every other family renders it as its system turn.
    */
  case Developer extends Role("developer")
  case User      extends Role("user")
  case Assistant extends Role("assistant")

  /** The result of a tool call, answering an assistant message that made one. */
  case Tool extends Role("tool")

object Role:
  def parse(s: String): Option[Role] = values.find(_.tag == s)

/** A function call and its parsed arguments. In a history, `id` associates results with
  * calls. A format that replays a JSON string verbatim also keeps its original spelling.
  */
final case class ToolCall(name: String, arguments: ujson.Value, id: Option[String] = None, rawArguments: Option[String] = None):
  // History fields do not change how a generated call appears in an event trace.
  override def toString: String = s"ToolCall($name,$arguments)"

  private[scallama] def argumentsJson: String = HistoryJson.compact(arguments)

object ToolCall:
  // Maximum Unicode code points in a constrained function name. Chosen, not measured.
  private[scallama] inline val MaxStrictNameLength = 64

  /** Keep the two-field pattern when a history also carries an ID and raw arguments. */
  final case class Parts(name: String, arguments: ujson.Value)
  def unapply(call: ToolCall): Parts = Parts(call.name, call.arguments)

/** Request JSON uses the ordinary ujson tree. An integer token is marked as one, so a schema's
  * `0` stays an integer while a fraction or an exponent keeps ujson's number and Python's
  * float spelling. Integer tokens below 2^53 in magnitude can recover their digits
  * from the double. A decimal that rounds to a whole number may still be a fraction.
  */
private[scallama] object HistoryJson extends ujson.AstTransformer[ujson.Value]:
  private[tokenizer] sealed abstract class IntegerToken(approximation: Double) extends ujson.Num(approximation):
    def digits: String

  private[tokenizer] final class SmallInteger(approximation: Double) extends IntegerToken(approximation):
    def digits: String = value.toLong.toString

  private[tokenizer] final class IntegerLiteral(approximation: Double, override val digits: String) extends IntegerToken(approximation)
  private[tokenizer] final class DecimalLiteral(approximation: Double, val digits: String) extends ujson.Num(approximation)

  /** A request seed must fit exactly, even when written with a decimal point or exponent. */
  def exactLong(number: ujson.Num): Option[Long] = number match
    case n: IntegerLiteral => n.digits.toLongOption
    case n: DecimalLiteral => scala.util.Try(new java.math.BigDecimal(n.digits).longValueExact()).toOption
    case ujson.Num(n) => Option.when(n.isWhole && n >= Long.MinValue.toDouble && n < Long.MaxValue.toDouble)(n.toLong)

  def scalar(value: ujson.Value): String = value match
    case n: IntegerToken => n.digits
    case other           => other.render()

  def compact(value: ujson.Value): String = transform(value, ujson.StringRenderer()).toString

  def transform[T](value: ujson.Value, visitor: upickle.core.Visitor[?, T]): T = value match
    case n: IntegerToken   => visitor.visitFloat64StringParts(n.digits, -1, -1, -1)
    case ujson.Arr(items)  => transformArray(visitor, items)
    case ujson.Obj(fields) => transformObject(visitor, fields)
    case scalar            => ujson.Value.transform(scalar, visitor)

  export ujson.Value.{visitFalse, visitNull, visitString, visitTrue}
  def visitArray(length: Int, index: Int) = new AstArrVisitor[scala.collection.mutable.ArrayBuffer](ujson.Arr(_))
  def visitJsonableObject(length: Int, index: Int) = new AstObjVisitor[upickle.core.LinkedHashMap[String, ujson.Value]](ujson.Obj(_))
  def visitFloat64StringParts(s: CharSequence, decimal: Int, exponent: Int, index: Int): ujson.Value =
    val number = ujson.Value.visitFloat64StringParts(s, decimal, exponent, index)
    if decimal < 0 && exponent < 0 then
      if math.abs(number.num) >= (1L << 53).toDouble then IntegerLiteral(number.num, s.toString)
      else SmallInteger(number.num)
    else number

/** @param toolCalls calls made in an assistant message
  * @param reasoning the reasoning that preceded an assistant message, when the client kept it
  *                  apart from the content
  * @param commentary progress text from the assistant's commentary channel
  * @param media     images and sounds that belong to the message; `content` has one
  *                  [[Message.MediaMark]] where each of them goes
  */
final case class Message(
    role: Role,
    content: String,
    toolCalls: Seq[ToolCall] = Nil,
    reasoning: Option[String] = None,
    media: Seq[Media] = Nil,
    commentary: Option[String] = None,
    toolCallId: Option[String] = None,
):
  /** A developer message as the system turn of a family that has no developer role. */
  def asSystem: Message = if role == Role.Developer then copy(role = Role.System) else this

  /** Only message content with accompanying media supplies positions for rows. Names,
    * schemas and other text can contain the Unicode object replacement character literally.
    */
  private[tokenizer] def body(text: String): PromptText =
    if media.isEmpty then PromptText.caller(text)
    else PromptText(text.split(Message.MediaMark, -1).iterator.zipWithIndex.flatMap { (s, i) =>
      val words = PromptText.caller(s).parts
      if i == 0 then words else PromptPart.MediaSlot +: words
    }.toVector)

  /** Inline reasoning shares the message's media positions. A separate reasoning field is text. */
  private[tokenizer] def thoughts(text: String): PromptText =
    if reasoning.isDefined then PromptText.caller(text) else body(text)

/** A stretch of a recording: `seconds` of it, from `from` seconds after its beginning. */
final case class Stretch(from: Double, seconds: Double):
  def until: Double = from + seconds

/** Something a message carries besides text, as the bytes of a file. */
enum Media:
  /** PNG, JPEG, GIF or BMP. */
  case Image(file: Array[Byte])

  /** WAV; any format the program ffmpeg reads, where that is installed. */
  case Audio(file: Array[Byte])

  /** Any format the program ffmpeg reads; all of it, or the stretch `part`. */
  case Video(file: Array[Byte], part: Option[Stretch] = None)

object Message:
  /** The five fields shared by chat formats. Harmony also reads the commentary field by name. */
  def unapply(m: Message): (Role, String, Seq[ToolCall], Option[String], Seq[Media]) =
    (m.role, m.content, m.toolCalls, m.reasoning, m.media)

  /** Stands for an image or a sound in the text of a message (the Unicode object replacement
    * character).
    */
  val MediaMark = "\uFFFC"

  /** Text that comes from outside, as content. The mark is ordinary text elsewhere (what
    * is copied from a document with a picture in it has one where the picture was), and
    * here it would be taken for the place of an image that the message does not have. It
    * gives way to the replacement character.
    */
  def plain(text: String): String = text.replace(MediaMark, "\uFFFD")

/** The name of the tool that each result among `messages` answers, by the place of the
  * result. The results follow the message with the calls, in the order of the calls; the
  * HTTP reader has already matched them by `tool_call_id`.
  */
private[tokenizer] def resultNames(messages: Seq[Message]): Map[Int, String] =
  messages.zipWithIndex.flatMap { (m, i) =>
    val following = messages.indices.drop(i + 1).takeWhile(j => messages(j).role == Role.Tool)
    following.zip(m.toolCalls).map((j, call) => j -> call.name)
  }.toMap
