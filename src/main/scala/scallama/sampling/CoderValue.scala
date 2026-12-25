package scallama.sampling

/** The value between parameter tags. Text is raw UTF-8, whereas collection members
  * have JSON quoting and escapes. Both syntaxes reserve the closing tag of the format.
  */
private[sampling] sealed trait CoderValue:
  def byte(b: Int): Option[CoderValue]
  def complete: Boolean

private[sampling] object CoderValue:
  // Use the JSON scalar decoder and enum trie, quoting only bytes with JSON syntax.
  private val controls = Vector.tabulate(32)(b => f"\\u$b%04x")
  def rawByte(s: JsonString, b: Int): Option[JsonString] =
    if b < 32 || b == '\\' then
      val escape = if b < 32 then controls(b) else "\\\\"
      escape.foldLeft(Option(s))((state, c) => state.flatMap(_.read(c)))
    else s.read(b)

  private final case class Raw(text: JsonString) extends CoderValue:
    def byte(b: Int) = rawByte(text, b).map(Raw(_))
    def complete = text.closes('"') && text.ending.nonEmpty

  private final case class Json(state: JsonState) extends CoderValue:
    def byte(b: Int) = state.byte(b).map(Json(_))
    def complete = state.complete

  private final case class Word(word: String, at: Int) extends CoderValue:
    def byte(b: Int) =
      if (at == 0 || complete) && (b == ' ' || b >= 9 && b <= 13) then Some(this)
      else Option.when(at < word.length && word(at) == b)(Word(word, at + 1))
    def complete = at == word.length

  private final case class Choices(values: Vector[CoderValue]) extends CoderValue:
    def byte(b: Int) = choice(values.flatMap(_.byte(b)))
    def complete = values.exists(_.complete)

  private def choice(values: Vector[CoderValue]): Option[CoderValue] = values match
    case Vector() => None
    case Vector(only) => Some(only)
    case _ => Some(Choices(values))

  /** Why these alternatives of one parameter cannot be written between its tags. Text has no
    * quotes there, and the reader takes what looks like another declared type for that type.
    */
  def problem(options: Vector[JsonSchema], tags: CallTags): Option[String] =
    val (texts, others) = options.partition {
      case JsonSchema.Names(_) | JsonSchema.Text(_, _) => true
      case _ => false
    }
    val anyOfItsType = others.forall {
      case JsonSchema.Scalar(JsonShape.Literal(_)) => false
      case JsonSchema.Scalar(_) => true
      case _ => false
    }
    if texts.exists { case JsonSchema.Names(values) => values.exists(_.contains(tags.value)); case _ => false } then
      Some(s"has a fixed string with the reserved delimiter ${tags.value}")
    else if options.sizeIs > 1 && options.contains(JsonSchema.Anything) then Some("allows any value beside other alternatives")
    else Option.when(texts.nonEmpty && !anyOfItsType)(
      "allows a string beside a constant, a bounded number, an array or an object, which this model's call format cannot tell apart")

  def apply(shape: JsonShape, tags: CallTags): CoderValue = shape match
    case JsonShape.Text(text) => Raw(JsonString(text))
    // Where no type is declared the reader takes the text as a string.
    case JsonShape.AnyValue(_) => free
    case JsonShape.Choice(options) => Choices(options.map(apply(_, tags)))
    case JsonShape.Bool if tags.words => Choices(Vector(Json(JsonState.initial(shape)), Word("True", 0), Word("False", 0)))
    case JsonShape.NullValue if tags.words => Choices(Vector(Json(JsonState.initial(shape)), Word("None", 0)))
    case _ => Json(JsonState.initial(shape))

  val free: CoderValue = Raw(JsonString(JsonText.Free))

  def ordinary(kinds: Set[String]): Option[CoderValue] =
    if kinds.isEmpty || kinds("string") then Some(free)
    else choice(kinds.iterator.collect {
      case "number" => JsonShape.Decimal
      case "integer" => JsonShape.Integer
      case "boolean" => JsonShape.Bool
      case "null" => JsonShape.NullValue
      case "array" => JsonShape.anyArray
      case "object" => JsonShape.anyObject
    }.map(apply(_, CallTags.Coder)).toVector)

  private sealed trait Framing:
    def canEnd: Boolean
    def byte(b: Int): Option[Framing]

  // The reader removes one leading LF or CRLF. A leading CR can still be data.
  private final case class First(body: Body, sawCR: Boolean) extends Framing:
    def canEnd = if sawCR then body.byte('\r').exists(_.canEnd) else body.canEnd
    def byte(b: Int): Option[Framing] =
      if b == '\n' then Some(body)
      else if sawCR then body.byte('\r').flatMap(_.byte(b))
      else if b == '\r' then Some(copy(sawCR = true))
      else body.byte(b)

  // Keep the value with *all* bytes consumed and whether it could end if the reader
  // stripped the trailing LF/CRLF here. A CR can still become the first framing byte.
  private final case class Body(value: Option[CoderValue], canEnd: Boolean, beforeCR: Option[Boolean]) extends Framing:
    def byte(b: Int): Option[Body] =
      val next = value.flatMap(_.byte(b))
      val complete = value.exists(_.complete)
      val end = if b == '\n' then beforeCR.getOrElse(complete) else next.exists(_.complete)
      val cr = Option.when(b == '\r')(complete)
      Option.when(next.nonEmpty || end || cr.contains(true))(Body(next, end, cr))

  private final case class Bare(value: CoderValue) extends Framing:
    def canEnd = value.complete
    def byte(b: Int): Option[Framing] = value.byte(b).map(Bare(_))

  /** Advance the data decoder and delimiter matcher together. On the first full
    * delimiter the reader commits, even if those bytes could also spell string data.
    */
  final class Cursor private (terminator: String, body: Option[Framing], matched: Int, mayClose: Boolean):
    def closed: Boolean = matched == terminator.length
    def byte(b: Int): Option[Cursor] =
      val start = b == '<'
      val count = if start then 1 else if matched > 0 && terminator(matched) == b then matched + 1 else 0
      val allowed = if start then body.exists(_.canEnd) else count > 0 && mayClose
      if count == terminator.length then Option.when(allowed)(new Cursor(terminator, None, count, true))
      else
        val next = body.flatMap(_.byte(b))
        Option.when(next.nonEmpty || allowed)(new Cursor(terminator, next, count, allowed))

  object Cursor:
    def apply(value: CoderValue, tags: CallTags): Cursor =
      val framing = if tags.padded then First(Body(Some(value), value.complete, None), false) else Bare(value)
      new Cursor(tags.value, Some(framing), 0, false)
