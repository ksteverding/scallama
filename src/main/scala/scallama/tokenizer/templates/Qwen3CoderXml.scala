package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scala.annotation.{tailrec, unroll}
import java.util.regex.Matcher.quoteReplacement

/** Coder puts the name in a tag and unquoted argument values between parameter tags. */
object Qwen3CoderXml extends ToolSyntax:
  /** What follows the list of functions in the prompts of Qwen3.5, Granite 4 and Nemotron Lightning. */
  private[templates] val Reminder =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n" +
      "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n" +
      "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
      "- Required parameters MUST be specified\n" +
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"

  private val open = "<tool_call>"
  private val close = "</tool_call>"
  private val endValue = "</parameter>"
  val markers = Some(Markers(open, close))
  def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
    template(open + "\n<function=") ++ function.fold(empty)(name => caller(name) ++ template(">\n"))

  private enum Phase:
    case Header, Member, End, Invalid
    case Value(key: String, format: ValueFormat, text: StringBuilder, first: Boolean)

  private val function = """\s*<function=([^<>\r\n]+)>""".r
  private val parameter = """\s*<parameter=([^<>\r\n]+)>""".r
  private val functionEnd = """\s*</function>""".r
  private val callEnd = """\s*</tool_call>""".r
  private val literals = """'(?:[^'\\]++|\\.)*+'|"(?:[^"\\]++|\\.)*+"|\b(?:True|False|None)\b""".r
  private val escape = """\\(?:x([0-9A-Fa-f]{2})|.)|"""".r

  /** Unsloth's history template writes lists and maps as Python repr text. This function
    * translates only the literals in that text, and leaves JSON to check the structure and
    * read the converted values.
    */
  private def collection(text: String): Either[BoundedJson.Problem, ujson.Value] =
    val json = literals.replaceAllIn(text, m => quoteReplacement(m.matched match
      case "True"  => "true"
      case "False" => "false"
      case "None"  => "null"
      case s =>
        val body = escape.replaceAllIn(s.substring(1, s.length - 1), e => quoteReplacement(e.matched match
          case "\\'" => "'"
          case "\""  => "\\\""
          case x if x.startsWith("\\x") => "\\u00" + e.group(1)
          case other => other
        ))
        "\"" + body + "\""
    ))
    BoundedJson.read(json, BoundedJson.depth)

  // Argument fragments from the SDK can preserve how a number was spelled, including inside
  // arrays and objects. Re-rendering a parsed ujson.Num here would round it through a Double.
  private case class Argument(value: ujson.Value, source: Option[String] = None):
    def json: String = source.getOrElse(HistoryJson.compact(value))

  private enum ValueFormat:
    case Text
    case Granite(declared: Set[String])
    case Coder(kinds: Set[String])

    def read(text: String, preserveJson: Boolean): Option[Argument] = this match
      case Text                            => Some(Argument(ujson.Str(text)))
      case Granite(kinds)                  => Granite4.argumentValue(text, kinds).map(Argument(_))
      case Coder(kinds) if kinds.isEmpty   => Some(Argument(ujson.Str(text)))
      case Coder(kinds) => typedValue(text, kinds, preserveJson) match
        case Right(Some(value)) => Some(value)
        case Left(_: BoundedJson.Problem.TooDeep) => None
        case _ => Option.when(kinds("string"))(Argument(ujson.Str(text)))

  private def valueFormat(kinds: Set[String], ordinaryGranite: Boolean): ValueFormat =
    if ordinaryGranite then if Granite4.readsText(kinds) then ValueFormat.Text else ValueFormat.Granite(kinds)
    else if kinds == Set("string") then ValueFormat.Text else ValueFormat.Coder(kinds)

  private def typedValue(text: String, kinds: Set[String], preserveJson: Boolean): Either[BoundedJson.Problem, Option[Argument]] =
    val literal = text.strip() match
      case "True" => "true"
      case "False" => "false"
      case "None" => "null"
      case other => other
    val parsed = BoundedJson.read(literal, BoundedJson.depth) match
      case Left(BoundedJson.Problem.Invalid) if kinds("array") || kinds("object") => collection(literal).map(Argument(_))
      case other => other.map(Argument(_, Option.when(preserveJson)(literal)))
    parsed.map(arg => Some(arg).filter(_.value match
      case ujson.Num(x)  => kinds("number") || kinds("integer") && (x.isWhole || preserveJson && literal.matches("-?[0-9]+"))
      case _: ujson.Obj  => kinds("object")
      case _: ujson.Arr  => kinds("array")
      case _: ujson.Bool => kinds("boolean")
      case ujson.Null    => kinds("null")
      case _             => false
    ))

  /** One call in progress. The caller owns the pending input and keeps the returned cursor
    * until the next chunk. If the returned cursor is missing, the outer closing tag was read.
    */
  final class Cursor private[Qwen3CoderXml] (
      tools: Seq[ujson.Value], streaming: Boolean, constrained: Boolean, granite: Boolean, phase: Phase, name: String, schema: ujson.Value,
      args: ujson.Obj, raw: StringBuilder, depth: Int, previous: List[ToolCall] = Nil,
  ):
    private def ordinaryGranite = granite && !constrained && !streaming
    private def completed = ResponseEvent.Calls((ToolCall(name, args) :: previous).reverse)

    private def next(p: Phase, fn: String = name, spec: ujson.Value = schema, graniteValues: Boolean = granite): Cursor =
      Cursor(tools, streaming, constrained, graniteValues, p, fn, spec, args, raw, depth, previous)
    private def piece(p: => ResponseEvent): Seq[ResponseEvent] = Option.when(streaming)(p).toSeq

    def unfinished(pending: String): Seq[ResponseEvent] =
      // After a tool result, Coder can emit the outer opener and then stop at once. In that
      // case no function or argument has started.
      if !ordinaryGranite && phase == Phase.Header && pending.isBlank then Nil
      else if constrained || streaming && name.nonEmpty then Seq(ResponseEvent.CallEnd(false))
      else Seq(ResponseEvent.Content(raw.result() + pending))

    /** None means more bytes are needed for this tag or value. */
    def advance(input: StringBuilder): Option[(Option[Cursor], Seq[ResponseEvent])] =
      def take(n: Int): String =
        val s = input.substring(0, n)
        input.delete(0, n)
        if !streaming || name.isEmpty then raw ++= s
        s
      def move(n: Int, dest: Cursor, events: Seq[ResponseEvent] = Nil) =
        take(n)
        Some((Some(dest), events))
      def invalid = Option.when(input.indexOf(">") >= 0)((Some(next(Phase.Invalid)), Nil))
      phase match
        case Phase.Header =>
          function.findPrefixMatchOf(input) match
            case Some(m) =>
              val fn = m.group(1).strip()
              val spec = tools.map(ChatTemplate.function).find(t => field(t, "name").flatMap(_.strOpt).contains(fn))
              if fn.isEmpty || (tools.nonEmpty && spec.isEmpty && !ordinaryGranite) then invalid
              else
                val ordinary = granite && (ordinaryGranite || !spec.flatMap(field(_, "strict")).contains(ujson.True))
                move(m.end, next(Phase.Member, fn, spec.flatMap(field(_, "parameters")).getOrElse(ujson.Obj()), ordinary),
                  piece(ResponseEvent.CallStart(fn)) ++ piece(ResponseEvent.Arguments("{")))
            case None => invalid
        case Phase.Member =>
          parameter.findPrefixMatchOf(input) match
            case Some(m) =>
              val key = if ordinaryGranite then m.group(1).trim else m.group(1)
              if args.obj.contains(key) && !ordinaryGranite then invalid
              else
                val format = valueFormat(DeclaredTypes.of(schema, key), granite)
                val prefix = (if args.obj.isEmpty then "" else ",") + ujson.Str(key).render() + ":" + (if format == ValueFormat.Text then "\"" else "")
                move(m.end, next(Phase.Value(key, format, StringBuilder(), true)), piece(ResponseEvent.Arguments(prefix)))
            case None => functionEnd.findPrefixMatchOf(input) match
              case Some(m) => move(m.end, next(Phase.End))
              case None    => invalid
        case Phase.Value(key, format, text, true) =>
          // Consume the line break that opens the value separately from the one that closes
          // it. Both may be in the same chunk, even when the value between them is empty.
          if input.isEmpty || input.length == 1 && input(0) == '\r' then None
          else
            val framing = if input.startsWith("\r\n") then 2 else if input.startsWith("\n") then 1 else 0
            move(framing, next(Phase.Value(key, format, text, false)))
        case Phase.Value(key, format, text, false) =>
          val at = input.indexOf(endValue)
          // Keep a delimiter that may be split across chunks, a trailing CR/LF and a high
          // surrogate in the input for the next chunk.
          val pending = if at >= 0 then 0 else (1 until endValue.length).reverse.find(n => input.endsWith(endValue.take(n))).getOrElse(0)
          val limit = if at >= 0 then at else input.length - pending
          val safe = if at >= 0 then limit else
            limit - input.substring(0, limit).reverseIterator.take(2).takeWhile(c => c == '\r' || c == '\n' || Character.isHighSurrogate(c)).size
          if safe == 0 && at < 0 then None
          else
            val body = take(safe)
            val part = if at < 0 then body else if body.endsWith("\r\n") then body.dropRight(2) else body.stripSuffix("\n")
            text ++= part
            val isString = format == ValueFormat.Text
            val bytes = if isString && part.nonEmpty then piece(ResponseEvent.Arguments(ujson.Str(part).render().drop(1).dropRight(1))) else Nil
            if at < 0 then Some((Some(next(Phase.Value(key, format, text, false))), bytes))
            else
              take(endValue.length)
              BoundedJson.atDepth(depth - 1)(format.read(text.result(), preserveJson = constrained && streaming)) match
                case Some(v) =>
                  args(key) = v.value
                  Some((Some(next(Phase.Member)), bytes ++ piece(ResponseEvent.Arguments(if isString then "\"" else v.json))))
                case None => Some((Some(next(Phase.Invalid)), bytes))
        case Phase.End =>
          callEnd.findPrefixMatchOf(input) match
            case Some(m) =>
              take(m.end)
              Some((None, if streaming then Seq(ResponseEvent.Arguments("}"), ResponseEvent.CallEnd(true)) else Seq(completed)))
            case None if ordinaryGranite && function.findPrefixMatchOf(input).isDefined =>
              // Ordinary Granite can enclose several function blocks in one pair of call tags.
              val header = Cursor(tools, streaming, constrained, granite, Phase.Header, "", ujson.Obj(), ujson.Obj(), raw, depth, ToolCall(name, args) :: previous)
              Some((Some(header), Nil))
            case None => invalid
        case Phase.Invalid =>
          val end = input.indexOf(close)
          Option.when(end >= 0) {
            take(end + close.length)
            (None, unfinished(""))
          }

  def begin(tools: Seq[ujson.Value], streaming: Boolean, constrained: Boolean = false, @unroll granite: Boolean = false, @unroll depth: Int = BoundedJson.depth): Cursor =
    Cursor(tools, streaming, constrained, granite, Phase.Header, "", ujson.Obj(), ujson.Obj(), StringBuilder(open), depth)

  def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] = parse(text, tools, granite = false)

  private[templates] def parse(text: String, tools: Seq[ujson.Value], granite: Boolean): Seq[ToolCall] =
    val input = StringBuilder(text + close)
    @tailrec def read(cursor: Cursor): Seq[ToolCall] = cursor.advance(input) match
      case Some((Some(next), _)) => read(next)
      case Some((None, Seq(ResponseEvent.Calls(calls)))) if input.isEmpty => calls
      case _ => Nil
    read(begin(tools, streaming = false, granite = granite))
