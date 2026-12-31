package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*

/** Qwen3.5 as its file has it if the model opens the block for thoughts itself. */
val Qwen35 = Qwen35Format()

/** Qwen3.5 whose prompt always opens the block. */
val Qwen35Thinking = Qwen35Format(opensReasoning = true, alwaysThinks = true)

/** Qwen3.5 whose prompt opens the block only when asked. */
val Qwen35Switchable = Qwen35Format(opensReasoning = true)

/** The turns of Qwen3.5, Qwen3.6, Qwen3.8 with its Flash Next, and Ornith. Calls are Coder's XML. No text has white space
  * around it, and an answer after the last question has its block for thoughts even if there
  * were none. The models differ in the points below, which `Qwen35Format.of` reads from the
  * template in the file.
  *
  * @param keepsThoughts whether every past answer has its block, not only those after the last
  *                      question
  * @param jsonScalars   whether truth values and null in past calls are written as in JSON, not
  *                      as in Python
  * @param efforts       the sentences that begin the system turn when the model reasons with
  *                      this effort. An effort without a sentence is the one the model has
  *                      without being told.
  * @param thinksUnasked whether the model reasons when a request leaves it open
  */
final case class Qwen35Format(opensReasoning: Boolean = false, override val alwaysThinks: Boolean = false, keepsThoughts: Boolean = false,
    jsonScalars: Boolean = false, efforts: Map[ReasoningEffort, String] = Map.empty, effort: Option[ReasoningEffort] = None,
    override val thinksUnasked: Boolean = false) extends Qwen3Family:
  import ReasoningEffort.{High, Max, XHigh}

  override def withEffort(level: Option[ReasoningEffort]): Qwen35Format = copy(effort = level)
  override def defaultEffort: Option[ReasoningEffort] = if efforts.isEmpty then super.defaultEffort else Some(XHigh)
  override val toolSyntax: Option[ToolSyntax] = Some(Qwen3CoderXml)

  override protected def repeated(text: String): String = text.strip()

  private def stated: Option[String] = efforts.get(effort.getOrElse(XHigh) match
    case High | Max => XHigh
    case level      => level)

  /** One turn for all system messages, though the publishers' templates refuse a second one. */
  override protected def systemTurns(system: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value]): PromptText =
    val texts = system.map(m => m.body(repeated(m.content))).filter(_.nonEmpty)
    val parts = Option.when(thinking)(stated).flatten.map(template) ++ Option.when(tools.nonEmpty)(announced(tools)) ++
      Option.when(texts.nonEmpty)(texts.joined("\n"))
    // Only the files without sentences for efforts write the turn of a blank message.
    if parts.isEmpty && (system.isEmpty || efforts.nonEmpty) then empty else turn(Role.System, parts.joined("\n\n"))

  private def announced(tools: Seq[ujson.Value]): PromptText =
    template("# Tools\n\nYou have access to the following functions:\n\n") ++ signatures(tools) ++ template(Qwen3CoderXml.Reminder)

  override protected def pastAnswer(history: RenderHistory, m: Message, current: Boolean, stableHistory: Boolean): PromptText =
    val AssistantText(reasoning, answer) = history.splitThinking(m)
    val thoughts = repeated(reasoning)
    val block = if current || keepsThoughts then pt"<think>\n${m.thoughts(thoughts)}\n</think>\n\n"
                else template(if stableHistory && thoughts.isEmpty then emptyThinking else "")
    val calls = m.toolCalls.map { call =>
      Qwen3Coder.call(call, if jsonScalars then Qwen3Coder.jsonArguments(call) else Qwen3Coder.arguments(call, itemLists = false))
    }
    block ++ Seq(m.body(repeated(answer)), calls.joined("\n")).filter(_.nonEmpty).joined("\n\n")

object Qwen35Format:
  private val sentence = """== '(low|medium|xhigh)' %}\s*\{%- set reasoning_instructions = '([^'\\]*)'""".r

  /** Whether a file of Qwen4's architecture has these turns and not Qwen4's own. Flash Next has:
    * its publisher gives it the template of Qwen3.8.
    */
  def recognizes(template: String): Boolean =
    template.contains("resolved_reasoning_effort") && template.contains("<think>\\n\\n</think>\\n\\n")

  /** The format of a file, by what its own template does. */
  def of(template: String): Qwen35Format =
    // The switchable template writes the assistant header, then emits the opening tag separately.
    val turns = if template.contains("enable_thinking") && template.contains("{{- '<think>\\n' }}") then Qwen35Switchable
                else if template.contains("assistant\\n<think>\\n") then Qwen35Thinking
                else Qwen35
    val always = template.contains("reasoning_content + '\\n</think>") && !template.contains("> ns.last_query_index")
    val sentences = sentence.findAllMatchIn(template).flatMap(m => ReasoningEffort.parse(m.group(1)).toOption.map(_ -> m.group(2)))
    turns.copy(keepsThoughts = always || template.contains("preserve_thinking is undefined"),
      jsonScalars = template.contains("args_value | string if args_value is string"), efforts = sentences.toMap)
