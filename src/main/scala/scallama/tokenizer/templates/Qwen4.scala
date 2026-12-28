package scallama.tokenizer.templates

import scallama.tokenizer.*

/** Qwen4's turns, as the template in the file of qwen4:35b-a3b writes them. The first turn is
  * a system turn that states the reasoning effort and announces the tools. The caller's
  * system message follows it as a turn of its own. Reasoning is written back into every
  * assistant turn without line breaks around it. Results of tools are `tool` turns, and calls
  * follow Qwen3.5's XML call format. The prompt always opens the reasoning block, and with
  * thinking off it closes the block again. The file's template reasons unless told not to,
  * and so does a request that does not say. Answering directly, qwen4:35b-a3b solved 93.2 %
  * of GSM8K on an RTX 4090 and 66.0 % of BFCL's parallel calls; with reasoning, it solved
  * 96.2 % and 89.5 %.
  *
  * @param effort what the first turn says with thinking on. The model knows low, high and
  *               xhigh. The engine's low is low; its medium and high are high; its xhigh and
  *               max are xhigh.
  */
final case class Qwen4(effort: Option[ReasoningEffort] = None) extends HistoryTemplate:
  override def withEffort(level: Option[ReasoningEffort]): Qwen4 = copy(effort = level)
  override def defaultEffort: Option[ReasoningEffort] = Some(ReasoningEffort.High)
  override val imageMarkers: Option[Markers[String]]         = Some(Markers("<|vision_start|>", "<|vision_end|>"))
  override def startsInReasoning(thinking: Boolean): Boolean = thinking
  override val thinksUnasked: Boolean                        = true
  override val toolSyntax: Option[ToolSyntax]                = Some(Qwen3CoderXml)
  val stops: Seq[String] = Seq("<|im_end|>", "<|endoftext|>")

  private def level(thinking: Boolean): String =
    if !thinking then "off" else effort match
      case Some(ReasoningEffort.Low)   => "low"
      case Some(ReasoningEffort.XHigh | ReasoningEffort.Max) => "xhigh"
      case _                           => "high"

  private val CallFormat =
    "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n" +
      "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"

  /** A text argument as it is, any other as JSON. */
  private def arguments(call: ToolCall): PromptText =
    call.arguments.objOpt.toSeq.flatMap(_.toSeq).map { (key, value) =>
      xmlHistoryParameter(key, value, value.strOpt.getOrElse(PyJson.render(value, None, HistoryJson.scalar)))
    }.joined()

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val messages = history.messages.map(_.asSystem)
    val sb = PromptBuilder()
    sb ++= s"<|im_start|>system\nReasoning effort is set to ${level(thinking)}."
    if tools.nonEmpty then
      sb ++= "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
      sb ++= "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
      tools.foreach { tool =>
        sb ++= "\n"
        sb.add(PyJson.parts(tool))
      }
      sb ++= CallFormat
    sb ++= "<|im_end|>\n"
    messages.foreach { m =>
      m.role match
        case Role.Assistant =>
          val AssistantText(reasoning, answer) = history.splitThinking(m)
          sb ++= "<|im_start|>assistant\n<think>"
          sb.add(m.thoughts(reasoning.strip()))
          sb ++= "</think>"
          sb.add(m.body(answer.strip()))
          m.toolCalls.foreach { call =>
            sb ++= "<tool_call>\n<function="
            sb.call(call.name)
            sb ++= ">\n"
            sb.add(arguments(call))
            sb ++= "</function>\n</tool_call>"
          }
          sb ++= "<|im_end|>\n"
        case Role.Tool =>
          sb ++= "<|im_start|>tool\n"
          sb.add(m.body(m.content))
          sb ++= "\n<|im_end|>\n"
        case _ =>
          sb ++= s"<|im_start|>${m.role.tag}\n"
          sb.add(m.body(m.content))
          sb ++= "<|im_end|>\n"
    }
    sb ++= (if thinking then "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>")
    sb.text
