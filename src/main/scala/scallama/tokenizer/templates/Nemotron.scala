package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*

/** Nemotron 3.5 Lightning, after the template in its published file. ChatML that always begins
  * with a system turn, even an empty one, and lists the tools there. Every past answer has a
  * reasoning block, which is empty before the last question. Calls are written as Qwen3 Coder's.
  */
object Nemotron extends HistoryTemplate:
  import Qwen3Coder.{extra, field, fields, python, tag}

  val stops: Seq[String] = Seq("</s>", "<|im_end|>")
  override val thinksUnasked = true
  override val toolSyntax: Option[ToolSyntax] = Some(Qwen3CoderXml)
  override def startsInReasoning(thinking: Boolean): Boolean = thinking

  private def json(v: ujson.Value): PromptText = caller(PyJson.render(v))
  private def described(v: ujson.Value): PromptText =
    field(v, "description").fold(empty)(d => tag("description", caller(python(d).strip())))

  private def parameter(name: String, spec: ujson.Value): PromptText =
    tag("parameter", tag("name", caller(name)) ++ field(spec, "type").fold(empty)(t => tag("type", caller(python(t)))) ++ described(spec) ++
      field(spec, "enum").fold(empty)(values => tag("enum", json(values))) ++
      extra(spec, itemLists = false, "name", "type", "description", "enum") ++ template("\n"))

  private def definition(tool: ujson.Value): PromptText =
    val function = ChatTemplate.function(tool)
    val schema = field(function, "parameters").map(DeclaredTypes.dereferenced).getOrElse(ujson.Obj())
    val parameters = field(schema, "properties").toSeq.flatMap(fields).map(parameter).joined() ++
      extra(schema, itemLists = false, "type", "properties", "required") ++
      field(schema, "required").fold(empty)(names => tag("required", json(names)))
    tag("function", tag("name", caller(function("name").str)) ++ described(function) ++ tag("parameters", parameters ++ template("\n")) ++
      extra(function, itemLists = false, "type", "name", "description", "parameters") ++ template("\n"))

  /** @param open whether the answer belongs to the last question, so that its reasoning stays */
  private def answer(history: RenderHistory, m: Message, open: Boolean): PromptText =
    val AssistantText(reasoning, text) = history.splitThinking(m)
    // A thought inside the content already has the line break that the template puts before a separate one.
    val thought = if !open || reasoning.isBlank then empty else template(if m.reasoning.isDefined then "\n" else "") ++ m.thoughts(reasoning)
    val said = template("<think>") ++ thought ++ template("</think>") ++ m.body(if open || m.toolCalls.isEmpty then text.stripTrailing else text)
    val calls = m.toolCalls.map(c => pt"<tool_call>\n<function=${c.name}>\n${Qwen3Coder.arguments(c, itemLists = false)}</function>\n</tool_call>\n")
    if calls.isEmpty then said else said ++ template("\n") ++ calls.joined()

  /** A call stands on a line of its own in the history, also behind an empty thought. */
  override protected def demandedTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stable: Boolean, opening: PromptText): PromptText =
    renderTurns(history, thinking, tools, stable) ++ template(if thinking then "" else "\n") ++ opening

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    val system = messages.headOption.filter(_.role == Role.System)
    val rest = messages.drop(system.size)
    val lastUser = rest.lastIndexWhere(_.role == Role.User)
    val out = PromptBuilder()
    out ++= "<|im_start|>system\n"
    system.foreach(m => out.add(m.body(m.content)))
    if tools.nonEmpty then
      if system.exists(_.content.nonEmpty) then out ++= "\n\n"
      out ++= "# Tools\n\nYou have access to the following functions:\n\n<tools>"
      tools.foreach(tool => out.add(definition(tool)))
      out ++= "\n</tools>"
      out ++= Qwen3CoderXml.Reminder
    out ++= "<|im_end|>\n"
    val groups = ChatTemplate.grouped(rest)
    groups.lazyZip(groups.scanLeft(0)(_ + _.length)).foreach { (group, index) =>
      val m = group.head
      out ++= s"<|im_start|>${if m.role == Role.Tool then Role.User.tag else m.role.tag}\n"
      m.role match
        case Role.Tool =>
          group.foreach { result =>
            out ++= "<tool_response>\n"
            out.add(result.body(result.content))
            out ++= "\n</tool_response>\n"
          }
        case Role.Assistant => out.add(answer(history, m, open = index > lastUser))
        case _              => out.add(m.body(m.content))
      out ++= "<|im_end|>\n"
    }
    out ++= "<|im_start|>assistant\n"
    out ++= (if thinking then "<think>\n" else "<think></think>")
    out.text
