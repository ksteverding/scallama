package scallama.tokenizer

import java.util.regex.Pattern
import scala.annotation.tailrec
import scala.util.Try

/** Recognizes incremental tool headers and validates complete native JSON envelopes. */
private[scallama] object JsonToolStream:
  enum Header:
    case Pending, Other
    case Named(name: String, argumentsAt: Int)

  private val jsonString = """("(?:[^"\\\x00-\x1f]++|\\.)*+")"""
  private def header(prefix: String, nameKey: String, argumentsKey: String): Pattern =
    Pattern.compile(raw"""$prefix"$nameKey"\s*:\s*$jsonString\s*,\s*"$argumentsKey"\s*:\s*\{""")

  private val qwen = header("""\s*\{\s*""", "name", "(?:parameters|arguments)")
  private val llamaObject = Pattern.compile("""\s*(?:<\|python_tag\|>\s*)?\{""")
  private val jsonSpace = """[ \t\r\n]*"""
  private val llamaNameKey = "(?:name|function)"
  private def llamaFields(ws: String): String = raw"""\{$ws(?:"type"$ws:$ws"function"$ws,$ws)?"""
  private val autoLlama = Pattern.compile(
    raw"""$jsonSpace(?:(<think>)|(</think>)|<\|python_tag\|>|${llamaFields(jsonSpace)}"$llamaNameKey")""")
  private val llama = header(
    """\s*(?:<\|python_tag\|>\s*)?""" + llamaFields("""\s*"""),
    llamaNameKey,
    "(?:parameters|arguments)",
  )

  def format(template: ChatTemplate): Option[Pattern] = template match
    case t: ChatTemplate.Qwen3Family if t.toolSyntax.exists(_.jsonArguments) => Some(qwen)
    case ChatTemplate.Llama3         => Some(llama)
    case _                           => None

  /** Where the name was written verbatim in a JSON call, after any opening marker.
    * The Llama header also accepts the narrower Qwen form. The name itself can be
    * "name" or "function", so a search for the spelling can find the key instead.
    */
  def nameAt(text: StringBuilder, name: String): Option[Int] =
    val brace = text.indexOf("{")
    if brace < 0 then None
    else
      val m = llama.matcher(text).region(brace, text.length)
      Option.when(m.lookingAt() && m.group(1) == s""""$name"""")(m.start(1) + 1)

  def readHeader(format: Pattern, text: CharSequence): Header =
    val m = format.matcher(text)
    if m.lookingAt() then
      Try(ujson.read(m.group(1)).str).toOption.filter(_.nonEmpty).fold(Header.Other)(Header.Named(_, m.end() - 1))
    else if m.hitEnd() then Header.Pending
    else Header.Other

  def startsLlamaObject(text: CharSequence): Boolean = llamaObject.matcher(text).lookingAt()

  /** A native tag, or a literal name/function key, turns an automatic answer into a call.
    * A preceding "type":"function" member alone can still be ordinary JSON.
    */
  enum LlamaPrefix:
    case Pending, Text, Call
    case Reasoning(open: Boolean, until: Int)

  def llamaPrefix(text: CharSequence): LlamaPrefix =
    val m = autoLlama.matcher(text)
    if m.lookingAt() then
      if m.start(1) >= 0 then LlamaPrefix.Reasoning(true, m.end())
      else if m.start(2) >= 0 then LlamaPrefix.Reasoning(false, m.end())
      else LlamaPrefix.Call
    else if m.hitEnd() then LlamaPrefix.Pending else LlamaPrefix.Text

  def decode(raw: String, llama: Boolean): Option[ToolCall] =
    for
      obj <- BoundedJson.generated(raw).flatMap(_.objOpt)
      name <- obj.get("name").orElse(obj.get("function").filter(_ => llama)).flatMap(_.strOpt) if name.nonEmpty
      args <- if llama then obj.get("parameters").orElse(obj.get("arguments"))
        else obj.get("arguments").orElse(obj.get("parameters")).orElse(Some(ujson.Obj()))
      if args.objOpt.nonEmpty
    yield ToolCall(name, args)

  /** In a buffered Qwen object even the closing tag can be a literal argument string. */
  def closingTag(text: StringBuilder, close: String): Int =
    val first = text.indexOf(close)
    val start = text.indexWhere(!_.isWhitespace)
    if first < 0 || start < 0 || text(start) != '{' then first
    else
      val (at, _) = ObjectBody().scan(text, Some(close), start + 1)
      text.indexOf(close, at)

  /** Alternate Llama headers may put the arguments before the name. Buffer these calls and
    * accept the sequence together. Split it only at semicolons between JSON objects.
    */
  def bufferedLlama(text: String): Seq[ToolCall] =
    val input = new StringBuilder(text)
    @tailrec def read(at: Int, calls: Vector[ToolCall]): Seq[ToolCall] =
      val prefix = llamaObject.matcher(input).region(at, input.length)
      if !prefix.lookingAt() then Nil
      else
        val (end, body) = ObjectBody().scan(input, None, prefix.end())
        val call = Option.when(body.depth == 0)(input.substring(prefix.end() - 1, end)).flatMap(decode(_, llama = true))
        call match
          case None => Nil
          case Some(found) =>
            input.indexWhere(!_.isWhitespace, end) match
              case -1 => calls :+ found
              case sep if input(sep) == ';' => read(sep + 1, calls :+ found)
              case _ => Nil
    read(0, Vector.empty)

  /** Keeps the native envelope until it can be validated. Its argument fragments may already
    * have reached the client. A later field can even override the name or arguments.
    */
  final class Call(name: String, header: String, llama: Boolean):
    private val raw = new StringBuilder(header.dropWhile(_ != '{'))
    private val argumentsAt = raw.length - 1

    def append(text: String): Unit = raw ++= text
    def length: Int = raw.length

    def valid(argumentsEnd: Int): Boolean = decode(raw.result(), llama).exists { call =>
      // Only fields after the arguments can change what the header already read.
      call.name == name && (raw.indexOf(",", argumentsEnd) < 0 || BoundedJson.generated(raw.substring(argumentsAt, argumentsEnd)).contains(call.arguments))
    }

  /** Tracks where an object ends across chunks, including braces and escapes inside strings.
    * The caller consumes the opening brace before starting the scan.
    */
  final case class ObjectBody(depth: Int = 1, quoted: Boolean = false, escaped: Boolean = false):
    def scan(text: StringBuilder, close: Option[String], at: Int = 0): (Int, ObjectBody) =
      scanUntil(text, i => text(i) == '<' && close.exists(m => m.startsWith(text.substring(i, (i + m.length).min(text.length)))), at)

    // A closing tag or the start of another call can interrupt a malformed object.
    // Leave even a partial marker for the reader, unless it is inside a JSON string.
    @tailrec final def scanUntil(text: StringBuilder, marker: Int => Boolean, at: Int = 0): (Int, ObjectBody) =
      if at == text.length || depth == 0 || (!quoted && marker(at)) then (at, this)
      else
        val next = text.charAt(at) match
          case _ if escaped    => copy(escaped = false)
          case '\\' if quoted  => copy(escaped = true)
          case '"'             => copy(quoted = !quoted)
          case '{' if !quoted  => copy(depth = depth + 1)
          case '}' if !quoted  => copy(depth = depth - 1)
          case _               => this
        next.scanUntil(text, marker, at + 1)
