package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scallama.tokenizer.ChatTemplate.function

/** Gemma 4 as Google's own template writes it. With thinking off, the template pre-fills an
  * empty reasoning block.
  */
object Gemma4 extends Gemma4Family(prefillsEmptyThinking = true):
  private[scallama] val quoteMarker = "<|\"|>"
  private[scallama] def bareKey(s: String): Boolean =
    s.nonEmpty && s.codePoints().allMatch(cp => Character.isLetterOrDigit(cp) || cp == '_' || cp == '-' || cp == '.')

/** The Gemma 4 models whose template leaves the answer's opening bare when thinking is off
  * (Nemotron 3.5 Bolt).
  */
object Gemma4Bare extends Gemma4Family(prefillsEmptyThinking = false)

/** The turn format of Gemma 4. A marker in the system turn switches reasoning on. Reasoning
  * arrives in a `<|channel>thought … <channel|>` block. Replies after the last user keep this
  * block.
  *
  * Tools use a notation of Gemma's own: objects with bare keys, and strings between `<|"|>`
  * tokens. A call is `<|tool_call>call:name{…}<tool_call|>`. Its results follow inside the
  * same model turn, and the model then continues that turn.
  */
sealed class Gemma4Family(prefillsEmptyThinking: Boolean) extends HistoryTemplate:
  import Gemma4.quoteMarker
  override val imageMarkers: Option[Markers[String]] = Some(Markers("<|image>", "<image|>"))
  override def sound(withImages: Boolean): Option[SoundPosition] = Some(SoundPosition.Between(Markers("<|audio>", "<audio|>")))
  private val Channel = "(?s)<\\|channel>.*?(<channel\\|>|$)".r

  /** What the prompt pre-fills when thinking is off. */
  private val EmptyThinking = "<|channel>thought\n<channel|>"

  /** The model ends a call by opening the response block that the caller has to fill. */
  val stops: Seq[String] = Seq("<turn|>", "<eos>", "<|tool_response>")

  override val reasoningMarkers: Markers[String] = Markers("<|channel>thought\n", "<channel|>")

  override private[scallama] def responseOpening(messages: Seq[Message], thinking: Boolean): PromptText =
    if thinking && messages.lastOption.exists(_.role == Role.Tool) then template(reasoningMarkers.open) else empty

  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    val pending = messages.iterator.scanLeft(0) { (calls, m) =>
      m.role match
        case Role.Assistant => m.toolCalls.size
        case Role.Tool      => calls - 1
        case _              => 0
    }
    Option.when(messages.iterator.zip(pending).exists((m, calls) => m.role == Role.Tool && calls <= 0))(
      "a Gemma tool result needs its preceding assistant call")

  override val toolSyntax: Option[ToolSyntax] = Some(new ToolSyntax:
    val markers = Some(Markers("<|tool_call>", "<tool_call|>"))
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template("<|tool_call>call:") ++ function.fold(empty)(name => caller(name) ++ template("{"))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      GemmaToolStream.parse(text)
  )

  private def quote(value: PromptText): PromptText = template(quoteMarker) ++ value ++ template(quoteMarker)
  private def quote(s: String): PromptText = quote(caller(s))
  private def renderKey(s: String): PromptText = if Gemma4.bareKey(s) then caller(s) else quote(s)

  private def sorted(fields: ujson.Value): Seq[(String, ujson.Value)] =
    fields.objOpt.fold(Seq.empty)(_.toSeq.sortBy(_(0).toLowerCase))

  /** A value in Gemma's notation; `escapeKeys` puts object keys between quote tokens. */
  private def argument(value: ujson.Value, escapeKeys: Boolean): PromptText = value match
    case ujson.Str(s)      => quote(s)
    case ujson.True        => template("true")
    case ujson.False       => template("false")
    case ujson.Null        => template("null")
    case ujson.Arr(items)  => pt"[${items.map(argument(_, escapeKeys)).joined(",")}]"
    case _: ujson.Obj      => pt"{${sorted(value).map((k, v) => pt"${if escapeKeys then quote(k) else renderKey(k)}:${argument(v, escapeKeys)}").joined(",")}}"
    case n: ujson.Num      => caller(PyJson.scalar(n))

  /** A list of types comes out as the template's `upper` filter prints a list. */
  private def upper(v: ujson.Value): String =
    v.arrOpt.fold(v.strOpt.getOrElse(""))(_.flatMap(_.strOpt).mkString("['", "', '", "']")).toUpperCase

  private def required(schema: ujson.Value): Seq[String] =
    schema.objOpt.flatMap(_.get("required")).flatMap(_.arrOpt).fold(Seq.empty)(_.toSeq.flatMap(_.strOpt))

  private val StandardKeys = Set("description", "type", "properties", "required", "nullable")

  /** The properties of a schema, each as `name:{description,…,type}`. */
  private def parameters(properties: ujson.Value, filterKeys: Boolean): PromptText =
    sorted(properties)
      .filter((key, _) => !(filterKeys && StandardKeys(key)))
      .map { (key, schema) =>
        val parts = Vector.newBuilder[PromptText]
        def field(name: String) = schema.objOpt.flatMap(_.get(name)).filterNot(_.isNull)
        field("description").flatMap(_.strOpt).filter(_.nonEmpty).foreach(d => parts += pt"description:${quote(d)}")
        val kind = field("type").fold("")(upper)
        kind match
          case "STRING" => field("enum").foreach(e => parts += pt"enum:${argument(e, escapeKeys = true)}")
          case "ARRAY" =>
            field("items").filter(_.objOpt.exists(_.nonEmpty)).foreach { items =>
              val inner = sorted(items).filterNot(_(1).isNull).map {
                case ("properties", props) => pt"properties:{${if props.objOpt.isDefined then parameters(props, false) else empty}}"
                case ("required", _)       => pt"required:[${required(items).map(quote).joined(",")}]"
                case ("type", tpe) =>
                  template("type:") ++ argument(tpe.arrOpt.fold[ujson.Value](ujson.Str(upper(tpe)))(a => ujson.Arr.from(a.map(upper))), escapeKeys = true)
                case (name, other) => pt"$name:${argument(other, escapeKeys = true)}"
              }
              parts += pt"items:{${inner.joined(",")}}"
            }
          case _ => ()
        if field("nullable").contains(ujson.True) then parts += template("nullable:true")
        if kind == "OBJECT" then
          field("properties").filter(_.objOpt.isDefined) match
            case Some(props) => parts += pt"properties:{${parameters(props, false)}}"
            case None        => parts += pt"properties:{${parameters(schema, true)}}"
          val needed = required(schema)
          if needed.nonEmpty then parts += pt"required:[${needed.map(quote).joined(",")}]"
        parts += pt"type:${quote(kind)}"
        pt"${renderKey(key)}:{${parts.result().joined(",")}}"
      }
      .joined(",")

  private def declaration(f: ujson.Value): PromptText =
    val sb = PromptBuilder()
    sb.add(pt"declaration:${f("name").str}{description:${quote(f.obj.get("description").flatMap(_.strOpt).getOrElse(""))}")
    f.obj.get("parameters").filter(_.objOpt.exists(_.nonEmpty)).foreach { raw =>
      val params = DeclaredTypes.dereferenced(raw)
      val fields = Vector.newBuilder[PromptText]
      params.obj.get("properties").filter(_.objOpt.exists(_.nonEmpty)).foreach(props => fields += pt"properties:{${parameters(props, false)}}")
      val needed = required(params)
      if needed.nonEmpty then fields += pt"required:[${needed.map(quote).joined(",")}]"
      params.obj.get("type").filter(upper(_).nonEmpty).foreach(tpe => fields += pt"type:${quote(upper(tpe))}")
      sb.add(pt",parameters:{${fields.result().joined(",")}}")
    }
    (sb ++= "}").text

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    unfit(messages, tools).foreach(problem => throw IllegalArgumentException(problem))
    val (system, rest) = messages.headOption match
      case Some(m) if m.role == Role.System => (Some(m), messages.tail)
      case _                                      => (None, messages)
    val sb = PromptBuilder()
    if thinking || system.nonEmpty || tools.nonEmpty then
      sb ++= "<|turn>system\n"
      if thinking then sb ++= "<|think|>\n"
      system.foreach(m => sb.add(m.body(m.content.trim)))
      tools.foreach { tool =>
        sb ++= "<|tool>"
        sb.add(declaration(function(tool)))
        sb ++= "<tool|>"
      }
      sb ++= "<turn|>\n"

    val lastUser = rest.lastIndexWhere(_.role == Role.User)
    // Tool results are written with the call they answer, so the turns are the other messages.
    val turns = rest.zipWithIndex.filter((m, _) => m.role != Role.Tool)
    for ((m, i), turn) <- turns.zipWithIndex do
      val previous = turns.lift(turn - 1).map((before, _) => before.role)
      m.role match
        case Role.Assistant =>
          val startsTurn = !previous.contains(Role.Assistant)
          if startsTurn then sb ++= "<|turn>model\n"
          if i > lastUser then
            m.reasoning.filter(_.nonEmpty).foreach { thoughts =>
              sb ++= "<|channel>thought\n"
              sb.call(thoughts)
              sb ++= "\n<channel|>"
            }
          // The API combines the generated preamble and calls in one message. Gemma's native
          // ordering puts an assistant text fragment first, followed by a call fragment.
          val content = (if history.literal(m) then m.content else Channel.replaceAllIn(m.content, "")).trim
          if stableHistory && prefillsEmptyThinking && startsTurn && m.reasoning.forall(_.isEmpty) &&
              (m.toolCalls.isEmpty || content.nonEmpty) then sb ++= EmptyThinking
          sb.add(m.body(content))
          m.toolCalls.foreach { call =>
            val args = sorted(call.arguments).map((k, v) => pt"${renderKey(k)}:${argument(v, escapeKeys = false)}").joined(",")
            sb ++= "<|tool_call>call:"
            sb.call(call.name)
            sb ++= "{"
            sb.add(args)
            sb ++= "}<tool_call|>"
          }
          val results = if m.toolCalls.isEmpty then Nil else rest.drop(i + 1).takeWhile(_.role == Role.Tool)
          results.zip(m.toolCalls).foreach { (result, call) =>
            sb ++= "<|tool_response>response:"
            sb.call(call.name)
            sb ++= "{value:"
            sb.add(quote(result.body(result.content)))
            sb ++= "}<tool_response|>"
          }
          val next = turns.lift(turn + 1).map(_._1.role)
          if m.toolCalls.nonEmpty && results.isEmpty then sb ++= "<|tool_response>"
          else if !next.contains(Role.Assistant) && (next.nonEmpty || results.isEmpty) then sb ++= "<turn|>\n"
        case role =>
          sb ++= s"<|turn>${role.tag}\n"
          sb.add(m.body(m.content.trim))
          sb ++= "<turn|>\n"
    // After a call, the model turn stays open: the results belong to that turn, and the model continues.
    val open = turns.lastOption.exists((last, _) => last.role == Role.Assistant && last.toolCalls.nonEmpty)
    if !open then
      sb ++= "<|turn>model\n"
      if !thinking && prefillsEmptyThinking then sb ++= EmptyThinking
    else sb.add(responseOpening(messages, thinking))
    sb.text
