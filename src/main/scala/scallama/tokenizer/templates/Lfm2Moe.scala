package scallama.tokenizer.templates

import scallama.gguf.GgufFile
import scallama.tokenizer.*
import PromptText.*
import scala.util.matching.Regex

/** Liquid's LFM2.5 keeps nonempty thoughts after the last user turn. The 24B prompt opens
  * the new thought, and in the 8B format the model writes the opening itself. Both list tools
  * at the end of the system turn and write calls as Python keyword arguments.
  */
final case class Lfm2MoeTemplate(opensReasoning: Boolean, escapes: Boolean, jsonLists: Boolean) extends HistoryTemplate:
  val stops: Seq[String] = Seq("<|im_end|>", "<|endoftext|>")
  override val alwaysThinks: Boolean = true
  override def reasonsBeforeJson: Boolean = true
  override def startsInReasoning(thinking: Boolean): Boolean = opensReasoning && (thinking || alwaysThinks)
  override val toolSyntax: Option[ToolSyntax] = Some(new ToolSyntax:
    val markers = Some(Markers("<|tool_call_start|>", "<|tool_call_end|>"))
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template("<|tool_call_start|>[") ++ function.fold(empty)(name => caller(name) ++ template("("))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      Lfm2MoeToolStream.parse(text, tools)
  )

  private def quoted(text: String): PromptText =
    val body = if escapes then text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "\\r") else text
    template("'") ++ caller(body) ++ template("'")

  /** Python's repr of a string as it appears in a list printed with `str`. */
  private def pythonString(text: String): PromptText =
    val quote = if text.contains('\'') && !text.contains('"') then '"' else '\''
    val escaped = text.flatMap {
      case '\\'             => "\\\\"
      case '\n'             => "\\n"
      case '\r'             => "\\r"
      case '\t'             => "\\t"
      case c if c == quote  => "\\" + c
      case c if c < ' '     => f"\\x${c.toInt}%02x"
      case c                => c.toString
    }
    template(quote.toString) ++ caller(escaped) ++ template(quote.toString)

  private def pythonRepr(value: ujson.Value): PromptText = value match
    case ujson.Str(text)   => pythonString(text)
    case ujson.Arr(items)  => template("[") ++ items.iterator.map(pythonRepr).joined(", ") ++ template("]")
    case ujson.Obj(fields) => template("{") ++ fields.iterator.map((k, v) => pythonString(k) ++ template(": ") ++ pythonRepr(v)).joined(", ") ++ template("}")
    case ujson.True        => caller("True")
    case ujson.False       => caller("False")
    case ujson.Null        => caller("None")
    case number            => caller(HistoryJson.scalar(number))

  private def argument(value: ujson.Value): PromptText = value match
    case ujson.Str(text)             => quoted(text)
    case _: ujson.Obj                => PyJson.parts(value)
    case _: ujson.Arr if jsonLists   => PyJson.parts(value)
    case _: ujson.Arr                => pythonRepr(value)
    case ujson.True                  => caller("True")
    case ujson.False                 => caller("False")
    case ujson.Null                  => caller("None")
    case number                      => caller(HistoryJson.scalar(number))

  private def call(call: ToolCall): PromptText =
    val fields = call.arguments.objOpt.fold(Seq.empty)(_.toSeq).map((name, value) => caller(name) ++ template("=") ++ argument(value))
    caller(call.name) ++ template("(") ++ fields.joined(", ") ++ template(")")

  private def calls(calls: Seq[ToolCall]): PromptText =
    template("<|tool_call_start|>[") ++ calls.iterator.map(call).joined(", ") ++ template("]<|tool_call_end|>")

  private def toolList(tools: Seq[ujson.Value]): PromptText =
    template("List of tools: [") ++ tools.iterator.map {
      case ujson.Str(text) => caller(text)
      case other           => PyJson.parts(other)
    }.joined(", ") ++ template("]")

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    val (system, rest) = messages.headOption match
      case Some(m) if m.role == Role.System => (Some(m), messages.tail)
      case _                                => (None, messages)
    val lastUser = rest.lastIndexWhere(_.role == Role.User)
    val out = PromptBuilder()
    out ++= "<|startoftext|>"
    if system.exists(_.content.nonEmpty) || tools.nonEmpty then
      out ++= "<|im_start|>system\n"
      system.foreach(m => out.add(m.body(m.content)))
      if tools.nonEmpty then
        if system.exists(_.content.nonEmpty) then out ++= "\n"
        out.add(toolList(tools))
      out ++= "<|im_end|>\n"
    rest.zipWithIndex.foreach { (m, i) =>
      out ++= s"<|im_start|>${m.role.tag}\n"
      m.role match
        case Role.Assistant =>
          val AssistantText(reasoning, answer) = history.splitThinking(m)
          val keep = i > lastUser
          if keep && reasoning.nonEmpty then
            out ++= "<think>"
            out.add(m.thoughts(reasoning))
            out ++= "</think>"
          val trimmed = !keep && !history.literal(m) && m.reasoning.isEmpty && m.content.contains("</think>")
          out.add(m.body(if trimmed then answer.trim else answer))
          if m.toolCalls.nonEmpty then out.add(calls(m.toolCalls))
        case _ => out.add(m.body(m.content))
      out ++= "<|im_end|>\n"
    }
    out ++= "<|im_start|>assistant\n"
    if opensReasoning then out ++= "<think>"
    out.text

object Lfm2MoeTemplate:
  /** The 24B-A2B prompt opens the thought and escapes argument strings. */
  val Thinking: Lfm2MoeTemplate = Lfm2MoeTemplate(opensReasoning = true, escapes = true, jsonLists = true)

  /** The 8B-A1B prompt leaves the thought to the model, escapes nothing and prints lists as Python. */
  val Bare: Lfm2MoeTemplate = Lfm2MoeTemplate(opensReasoning = false, escapes = false, jsonLists = false)

  // Only the generation block tells these forms apart. Both use think tags in the history.
  private val Comment = """(?s)\{#.*?(?:#\}|\z)""".r
  private val Generation = """\{%-?\s*if\s+add_generation_prompt\s*(-?)%\}([^%]*)\{%(-?)\s*endif\s*-?%\}\s*\z""".r
  private val Literal = """(?:\s*\{\{-|\{\{)\s*(['"])([^'"]*)\1\s*(?:-\}\}\s*|\}\})""".r
  private val Size = """(?i)(?<![a-z0-9.])(8|24)b\b""".r

  /** What `file` says about its size: its size label and its name. A file with neither, as the 8B
    * in the Ollama store is, is known by the shape that only this size has.
    */
  def labels(file: GgufFile): Seq[String] =
    val written = Seq("general.size_label", "general.name").flatMap(file.get[String](_))
    def is8B = file.get[String]("general.architecture").contains("lfm2moe") &&
      file.get[Int]("lfm2moe.block_count").contains(24) && file.get[Int]("lfm2moe.expert_count").contains(32)
    if written.isEmpty && is8B then Seq("8B") else written

  def select(source: Option[String], labels: Seq[String]): Option[ChatTemplate] =
    source.filterNot(_.isBlank) match
      case Some(text) =>
        Generation.findFirstMatchIn(Comment.replaceAllIn(text, "")).flatMap { found =>
          val start = if found.group(1).nonEmpty then found.group(2).stripLeading else found.group(2)
          val body = if found.group(3).nonEmpty then start.stripTrailing else start
          Literal.replaceAllIn(body, m => Regex.quoteReplacement(m.group(2).replace("\\n", "\n"))) match
            case "<|im_start|>assistant\n<think>" => Some(Thinking)
            case "<|im_start|>assistant\n"        => Some(Bare)
            case _ => None
        }
      case None =>
        // The 8B file from Ollama has no embedded template.
        val choices = labels.flatMap { label =>
          if label.equalsIgnoreCase("32x959M") then Seq(Bare)
          else Size.findAllMatchIn(label).map(m => if m.group(1) == "24" then Thinking else Bare)
        }
        choices.distinct match
          case Seq(one) => Some(one)
          case _        => None
