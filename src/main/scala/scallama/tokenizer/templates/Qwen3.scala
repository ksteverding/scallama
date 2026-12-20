package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scallama.tokenizer.ChatTemplate.{grouped, trimNewlines}
import scala.util.Try

/** ChatML as used by Qwen3. With `thinking` off, an empty reasoning block is pre-filled so the
  * model answers directly. Tools are announced in the system turn; calls and results are
  * JSON inside `<tool_call>` and `<tool_response>` tags.
  */
object Qwen3 extends Qwen3Family(opensReasoning = false)

/** The Qwen3 releases that always reason: the prompt opens the reasoning block, and the model
  * only writes its end.
  */
object Qwen3Thinking extends Qwen3Family(opensReasoning = true):
  override def alwaysThinks: Boolean = true

/** Qwen3.5 as its own file says tools: Coder's XML calls, in this family's turns. The
  * wording was read from the templates of qwen3.5:0.8b and qwen3.5 (9B).
  */
object Qwen35 extends Qwen3Family(opensReasoning = false, xmlCalls = true)

/** Qwen3.5 whose prompt always opens the reasoning block. */
object Qwen35Thinking extends Qwen3Family(opensReasoning = true, xmlCalls = true):
  override def alwaysThinks: Boolean = true

/** Qwen3.5 whose prompt opens the reasoning block only when asked. */
object Qwen35Switchable extends Qwen3Family(opensReasoning = true, xmlCalls = true)

/** @param opensReasoning whether the prompt, not the model, opens a reasoning block
  * @param xmlCalls        whether calls are `<function=…>` and `<parameter=…>` elements (Qwen3.5)
  *                        and not a JSON object (Qwen3)
  */
sealed class Qwen3Family(opensReasoning: Boolean, xmlCalls: Boolean = false) extends HistoryTemplate:
  override val imageMarkers: Option[Markers[String]]        = Some(Markers("<|vision_start|>", "<|vision_end|>"))
  override def startsInReasoning(thinking: Boolean): Boolean = opensReasoning && thinking

  val stops: Seq[String] = Seq("<|im_end|>", "<|endoftext|>")

  /** What the prompt pre-fills when thinking is off. */
  private val EmptyThinking = "<think>\n\n</think>\n\n"

  /** What follows the function signatures in a Qwen3.5 prompt. */
  private val XmlReminder =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n" +
      "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n" +
      "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
      "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
      "- Required parameters MUST be specified\n" +
      "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
      "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"

  override val toolSyntax: Option[ToolSyntax] = Some(if xmlCalls then Qwen3CoderXml else new ToolSyntax:
    override val jsonArguments = true
    val markers = Some(Markers("<tool_call>", "</tool_call>"))
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template("<tool_call>\n{\"name\": \"") ++ function.fold(empty)(name => caller(name) ++ template("\", \"arguments\": {"))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      Try {
        val call = BoundedJson.generated(text.trim).get
        ToolCall(call("name").str, call.obj.get("arguments").orElse(call.obj.get("parameters")).getOrElse(ujson.Obj()))
      }.toOption.toSeq
  )

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    val sb     = PromptBuilder()
    val system = messages.headOption.filter(_.role == Role.System)
    if tools.nonEmpty && xmlCalls then
      sb ++= "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
      tools.foreach { tool =>
        sb ++= "\n"
        sb.add(PyJson.parts(tool))
      }
      sb ++= "\n</tools>" ++= XmlReminder
      system.map(m => m.body(m.content.strip())).filter(_.nonEmpty).foreach { text =>
        sb ++= "\n\n"
        sb.add(text)
      }
      sb ++= "<|im_end|>\n"
    else if tools.nonEmpty then
      sb ++= "<|im_start|>system\n"
      system.foreach { m =>
        sb.add(m.body(m.content))
        sb ++= "\n\n"
      }
      sb ++= "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
      sb ++= "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
      tools.foreach { tool =>
        sb ++= "\n"
        sb.add(PyJson.parts(tool))
      }
      sb ++= "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
      sb ++= "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n"
    else system.foreach { m =>
      sb ++= "<|im_start|>system\n"
      sb.add(m.body(m.content))
      sb ++= "<|im_end|>\n"
    }

    val rest      = if system.isDefined then messages.tail else messages
    val lastQuery = rest.lastIndexWhere(_.role == Role.User)
    // Each group with the index of its first message.
    val groups = grouped(rest)
    groups.lazyZip(groups.scanLeft(0)(_ + _.length)).foreach { (group, index) =>
      val m = group.head
      m.role match
        case Role.Tool =>
          sb ++= "<|im_start|>user"
          group.foreach { result =>
            sb ++= "\n<tool_response>\n"
            sb.add(result.body(result.content))
            sb ++= "\n</tool_response>"
          }
          sb ++= "<|im_end|>\n"
        case Role.Assistant =>
          val AssistantText(reasoning, answer) = history.splitThinking(m)
          val content             = if xmlCalls then answer.strip() else answer.dropWhile(_ == '\n')
          val thoughts            = trimNewlines(reasoning)
          sb ++= "<|im_start|>assistant\n"
          // Reasoning is kept only for the steps that follow the last user message.
          if index > lastQuery && thoughts.nonEmpty then
            sb ++= "<think>\n"
            sb.add(m.thoughts(thoughts))
            sb ++= "\n</think>\n\n"
          else if stableHistory && thoughts.isEmpty then sb ++= EmptyThinking
          sb.add(m.body(content))
          m.toolCalls.zipWithIndex.foreach { (call, i) =>
            if xmlCalls then
              sb ++= (if i > 0 then "\n" else if content.nonEmpty then "\n\n" else "")
              sb ++= "<tool_call>\n<function="
              sb.call(call.name)
              sb ++= ">\n"
              sb.add(Qwen3Coder.arguments(call, itemLists = false))
              sb ++= "</function>\n</tool_call>"
            else
              if i > 0 || content.nonEmpty then sb ++= "\n"
              sb ++= "<tool_call>\n{\"name\": \""
              sb.call(call.name)
              sb ++= "\", \"arguments\": "
              sb.add(PyJson.parts(call.arguments, None, HistoryJson.scalar))
              sb ++= "}\n</tool_call>"
          }
          sb ++= "<|im_end|>\n"
        case _ =>
          sb ++= s"<|im_start|>${m.role.tag}\n"
          sb.add(m.body(m.content))
          sb ++= "<|im_end|>\n"
    }
    sb ++= "<|im_start|>assistant\n"
    if !thinking then sb ++= EmptyThinking
    else if opensReasoning then sb ++= "<think>\n"
    sb.text
