package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scallama.tokenizer.ChatTemplate.{function, grouped}

/** ChatML as used by Granite 4. A system turn is always present, and assistant turns carry a
  * reasoning block that is empty in the history and when thinking is off. Calls are written
  * as `<function=…>` blocks with one `<parameter=…>` block per argument.
  */
object Granite4 extends HistoryTemplate:
  val stops: Seq[String] = Seq("<|im_end|>", "<|end_of_text|>")

  override def startsInReasoning(thinking: Boolean): Boolean = thinking

  private def declared(fn: ujson.Value, key: String): Set[String] =
    fn.objOpt.flatMap(_.get("parameters")).fold(Set.empty)(DeclaredTypes.of(_, key))

  /** A string, or a string or null, is taken as it is written: ordinary Granite writes no quotes. */
  private[templates] def readsText(declared: Set[String]): Boolean =
    declared("string") && declared.subsetOf(Set("string", "null"))

  /** Ordinary Granite reads JSON when possible and otherwise preserves the literal text.
    * Only declared booleans and nulls also use Python's scalar spellings.
    */
  private[templates] def argumentValue(raw: String, declared: Set[String]): Option[ujson.Value] =
    raw.trim match
      case _ if readsText(declared)         => Some(ujson.Str(raw))
      case "True" if declared("boolean")    => Some(ujson.True)
      case "False" if declared("boolean")   => Some(ujson.False)
      case "None" if declared("null")       => Some(ujson.Null)
      case _                                => DeclaredTypes.read(raw, declared).toOption

  override val toolSyntax: Option[ToolSyntax] = Some(new ToolSyntax:
    val markers = Some(Markers("<tool_call>", "</tool_call>"))
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template("<tool_call>\n<function=") ++ function.fold(empty)(name => caller(name) ++ template(">\n"))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      Qwen3CoderXml.parse(text, tools, granite = true)
  )

  private val Instructions =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n" +
      "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n" +
      "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
      "- Required parameters MUST be specified\n" +
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n" +
      "</IMPORTANT>"

  /** An argument value as the template prints it: JSON for containers, plain text otherwise. */
  private def argumentText(value: ujson.Value): String = value match
    case ujson.Str(s)                => s
    case _: ujson.Obj | _: ujson.Arr => PyJson.render(value, None, HistoryJson.scalar)
    case ujson.True                  => "True"
    case ujson.False                 => "False"
    case ujson.Null                  => "None"
    case other                       => HistoryJson.scalar(other)

  private def ordinaryTool(tools: Seq[ujson.Value], name: String): Option[ujson.Value] =
    tools.iterator.map(function).find(_.obj.get("name").contains(ujson.Str(name))).filterNot(_.obj.get("strict").contains(ujson.True))

  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    val limit = BoundedJson.depth - 1
    (for
      (message, i) <- messages.iterator.zipWithIndex
      (call, j) <- message.toolCalls.iterator.zipWithIndex
      fn <- ordinaryTool(tools, call.name).iterator
      fields <- call.arguments.objOpt.iterator
      case (key, ujson.Str(raw)) <- fields.iterator
      if !readsText(declared(fn, key)) && BoundedJson.read(raw, limit).left.exists {
        case _: BoundedJson.Problem.TooDeep => true
        case _ => false
      }
    yield s"messages[$i].tool_calls[$j].function.arguments.$key exceeds the maximum JSON depth of ${limit + 1}").nextOption()

  private def historyText(key: String, value: ujson.Value, ordinary: Option[ujson.Value]): String =
    val text = argumentText(value)
    // Keep the template's spelling unless this ordinary tool would read a different type or string.
    (ordinary, value) match
      case (Some(fn), _: ujson.Str | _: ujson.Bool | ujson.Null) if !argumentValue(text, declared(fn, key)).contains(value) =>
        value.render()
      case _ => text

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    val (system, rest) = messages.headOption match
      case Some(m) if m.role == Role.System => (m.body(m.content), messages.tail)
      case _                                      => (empty, messages)
    val sb = PromptBuilder()
    sb ++= "<|im_start|>system\n"
    sb.add(system)
    if tools.nonEmpty then
      if system.nonEmpty then sb ++= "\n\n"
      sb ++= "# Tools\n\nYou have access to the following functions:\n\n<tools>"
      tools.map(function).foreach { f =>
        val fields = f.obj.iterator.filter((k, _) => k != "defer_loading" && k != "strict").map((k, v) => pt"${PyJson.string(k)}: ${PyJson.parts(v)}")
        sb.add(pt"\n{${fields.joined(", ")}}")
      }
      sb ++= "\n</tools>"
      sb ++= Instructions
    sb ++= "<|im_end|>\n"

    val lastUser = rest.lastIndexWhere(_.role == Role.User)
    // Each group with the index of its first message.
    val groups = grouped(rest)
    groups.lazyZip(groups.scanLeft(0)(_ + _.length)).foreach { (group, index) =>
      val m = group.head
      m.role match
        case Role.Tool =>
          sb ++= "<|im_start|>user\n"
          group.foreach { result =>
            sb ++= "<tool_response>\n"
            sb.add(result.body(result.content))
            sb ++= "\n</tool_response>\n"
          }
          sb ++= "<|im_end|>\n"
        case Role.Assistant =>
          val content = m.body(m.content)
          val full = m.reasoning.filter(_.trim.nonEmpty) match
            case Some(reasoning) => pt"<think>\n$reasoning\n</think>\n$content"
            case None if !history.literal(m) && m.content.stripLeading.startsWith("<think>") => content
            case None if !history.literal(m) && m.content.contains("</think>") => template("<think>") ++ content
            case None => pt"<think></think>$content"
          // Before the last user message, only the answer following the last closing tag is kept.
          val body = if index >= lastUser then full
          else if history.literal(m) then pt"<think></think>$content"
          else
            val value = full.text
            val end = value.lastIndexOf("</think>")
            pt"<think></think>${if end < 0 then full else full.slice(end + "</think>".length, value.length)}"
          sb ++= "<|im_start|>assistant\n"
          sb.add(body.trimmed)
          if m.toolCalls.nonEmpty then
            sb ++= "\n"
            m.toolCalls.foreach { call =>
              val ordinary = ordinaryTool(tools, call.name)
              sb ++= "<tool_call>\n<function="
              sb.call(call.name)
              sb ++= ">\n"
              call.arguments.objOpt.foreach(_.foreach((k, v) => sb.add(xmlHistoryParameter(k, v, historyText(k, v, ordinary)))))
              sb ++= "</function>\n</tool_call>\n"
            }
          sb ++= "<|im_end|>\n"
        case _ =>
          sb ++= s"<|im_start|>${m.role.tag}\n"
          sb.add(m.body(m.content))
          sb ++= "<|im_end|>\n"
    }
    sb ++= (if thinking then "<|im_start|>assistant\n<think>\n" else "<|im_start|>assistant\n<think></think>")
    sb.text
