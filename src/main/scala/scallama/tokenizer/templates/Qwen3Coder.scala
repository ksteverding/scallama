package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*

/** The raw XML reader ends a value at the first literal closing tag and removes one
  * framing line break. Collections can spell the closing tag inside a JSON string.
  */
private[templates] def xmlHistoryParameter(name: String, argument: ujson.Value, rendered: String): PromptText =
  val text = argument match
    case _: ujson.Obj | _: ujson.Arr if rendered.contains("</parameter>") =>
      PyJson.render(argument, None, HistoryJson.scalar).replace("</parameter>", "<\\/parameter>")
    case _ => rendered
  // A framing LF after a data CR would be read as a single CRLF line break.
  val lineEnd = if text.endsWith("\r") then "" else "\n"
  pt"<parameter=$name>\n$text${template(lineEnd)}</parameter>\n"

/** The Coder releases use ChatML turns and XML function descriptions. The publisher
  * and the Unsloth GGUF use the same call syntax but render schema fields differently.
  * Their templates were checked at Qwen/Qwen3-Coder-30B-A3B-Instruct revision b2cff646
  * and unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF revision b17cb02d.
  */
final class Qwen3Coder(source: String) extends ChatTemplate:
  import Qwen3Coder.{field, fields, python, tag}

  val stops = Seq("<|im_end|>", "<|endoftext|>")
  override val toolSyntax = Some(Qwen3CoderXml)
  /** The Coder releases do not reason; Qwen3.5 and Qwen4 write calls like them and do. */
  override def thoughtMarkers: Option[Markers[String]] = None

  private val itemLists = source.contains("macro render_item_list(")
  // The trained tool instructions are a literal in both templates. Keep the wording
  // supplied with the weights, including its example and line breaks.
  private val reminder = """'(\\n\\nIf you choose to call a function[^']*)'""".r
    .findFirstMatchIn(source).fold("")(_.group(1).replace("\\n", "\n"))

  private def value(v: ujson.Value): String = Qwen3Coder.value(v, itemLists)
  private def extra(v: ujson.Value, skip: String*): PromptText = Qwen3Coder.extra(v, itemLists, skip*)

  private def list(v: ujson.Value, key: String): PromptText =
    field(v, key).flatMap(_.arrOpt).filter(_.nonEmpty).fold(empty) { xs =>
      tag(key, caller(xs.map(x => x.strOpt.fold(python(x))(s => s"`$s`")).mkString("[", ", ", "]")))
    }

  private def parameter(name: String, spec: ujson.Value): PromptText =
    val base = tag("name", caller(name)) ++ field(spec, "type").fold(empty)(v => tag("type", caller(python(v)))) ++
      field(spec, "description").fold(empty)(d => tag("description", caller(python(d).strip())))
    val rest = if itemLists then list(spec, "enum") ++ extra(spec, "type", "description", "enum", "required") ++ list(spec, "required")
               else extra(spec, "name", "type", "description")
    tag("parameter", base ++ rest ++ template("\n"))

  private def definition(tool: ujson.Value): PromptText =
    val fn = ChatTemplate.function(tool)
    val schema = field(fn, "parameters").map(DeclaredTypes.dereferenced).getOrElse(ujson.Obj())
    val description = field(fn, "description").map(v => python(v).strip()).orElse(Option.when(itemLists)(""))
    val params = field(schema, "properties").toSeq.flatMap(fields).map(parameter).joined() ++
      (if itemLists then list(schema, "required") else extra(schema, "type", "properties"))
    val rest = if itemLists then field(fn, "return").fold(empty)(v => tag("return", caller(value(v)))) else extra(fn, "type", "name", "description", "parameters")
    tag("function", tag("name", caller(fn("name").str)) ++ description.fold(empty)(s => tag("description", caller(s))) ++ tag("parameters", params ++ template("\n")) ++ rest ++ template("\n"))

  private def history(call: ToolCall): PromptText =
    pt"\n<tool_call>\n<function=${call.name}>\n${Qwen3Coder.arguments(call, itemLists)}</function>\n</tool_call>"

  override def renderParts(incoming: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = incoming.map(_.asSystem)
    val system = messages.headOption.filter(_.role == Role.System)
    val introduction = system.map(m => m.body(m.content)).orElse(Option.when(tools.nonEmpty)(template("You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.")))
    val out = PromptBuilder()
    introduction.foreach { text =>
      out ++= "<|im_start|>system\n"
      out.add(text)
      if tools.nonEmpty then
        out ++= (if itemLists then "" else "\n\n# Tools")
        out ++= "\n\nYou have access to the following functions:\n\n<tools>"
        tools.foreach(tool => out.add(definition(tool)))
        out ++= "\n</tools>"
        out ++= reminder
      out ++= "<|im_end|>\n"
    }
    ChatTemplate.grouped(messages.drop(system.size)).zipWithIndex.foreach { (group, i) =>
      val m = group.head
      m.role match
        case Role.Tool =>
          if i > 0 then out ++= "<|im_start|>user\n"
          group.foreach { result =>
            out ++= "<tool_response>\n"
            out.add(result.body(result.content))
            out ++= "\n</tool_response>\n"
          }
          out ++= "<|im_end|>\n"
        case Role.Assistant if m.toolCalls.nonEmpty =>
          val preface = Option(m.content.strip()).filter(_.nonEmpty)
          out ++= "<|im_start|>assistant"
          preface.foreach { text =>
            out ++= "\n"
            out.add(m.body(text))
            out ++= "\n"
          }
          m.toolCalls.foreach(call => out.add(history(call)))
          out ++= "<|im_end|>\n"
        case _ =>
          out ++= s"<|im_start|>${m.role.tag}\n"
          out.add(m.body(m.content))
          out ++= "<|im_end|>\n"
    }
    out ++= "<|im_start|>assistant\n"
    out.text

object Qwen3Coder:
  private[templates] def tag(name: String, value: PromptText): PromptText = template(s"\n<$name>") ++ value ++ template(s"</$name>")
  private[templates] def fields(v: ujson.Value): Seq[(String, ujson.Value)] = v.objOpt.toSeq.flatMap(_.toSeq)
  private[templates] def field(v: ujson.Value, k: String): Option[ujson.Value] = v.objOpt.flatMap(_.get(k))

  /** The fields of a schema that have no place of their own, each in a tag of its name. */
  private[templates] def extra(v: ujson.Value, itemLists: Boolean, skip: String*): PromptText =
    fields(v).collect { case (k, x) if !skip.contains(k) => pt"\n<$k>${value(x, itemLists)}</$k>" }.joined()

  /** Jinja's string filter uses Python spelling for scalars and repr for collection members. */
  private[templates] def python(v: ujson.Value, scalar: ujson.Value => String = _.render()): String = v match
    case ujson.Str(s)  => s
    case ujson.Bool(b) => if b then "True" else "False"
    case ujson.Null    => "None"
    case ujson.Arr(xs) => xs.map(repr(_, scalar)).mkString("[", ", ", "]")
    case ujson.Obj(xs) => xs.iterator.map((k, x) => s"${repr(ujson.Str(k), scalar)}: ${repr(x, scalar)}").mkString("{", ", ", "}")
    case n             => scalar(n)

  private def repr(v: ujson.Value, scalar: ujson.Value => String): String = v.strOpt.fold(python(v, scalar)) { s =>
    val quote = if s.contains('\'') && !s.contains('"') then '"' else '\''
    val text = s.flatMap {
      case '\\' => "\\\\"
      case '\n' => "\\n"
      case '\r' => "\\r"
      case '\t' => "\\t"
      case c if c == quote => "\\" + c
      case c if Character.isISOControl(c) => f"\\x${c.toInt}%02x"
      case c => c.toString
    }
    s"$quote$text$quote"
  }

  private[templates] def value(v: ujson.Value, itemLists: Boolean, scalar: ujson.Value => String = _.render()): String =
    if v.objOpt.nonEmpty || (!itemLists && v.arrOpt.nonEmpty) then PyJson.render(v, None, scalar) else python(v, scalar)

  /** The parameters of a call as the templates write them into the history: Jinja's `tojson`
    * for collections, its string filter for the rest. `itemLists` is the GGUF's reading,
    * which writes collections as Python literals too.
    */
  private[templates] def arguments(call: ToolCall, itemLists: Boolean): PromptText =
    call.arguments.objOpt.toSeq.flatMap(_.toSeq).map { (key, v) =>
      val text = if itemLists then python(v, HistoryJson.scalar) else value(v, itemLists, HistoryJson.scalar)
      xmlHistoryParameter(key, v, text)
    }.joined()
