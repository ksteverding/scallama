package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import scallama.tokenizer.ChatTemplate.{grouped, trimNewlines}
import scala.util.Try

/** ChatML turns with a block for thoughts, as Qwen's models have had them since Qwen3. Tools are
  * announced in the system turn. Their results come back in a user turn, inside
  * `<tool_response>` tags.
  */
trait Qwen3Family extends HistoryTemplate:
  /** Whether the prompt opens the block for thoughts instead of the model. */
  def opensReasoning: Boolean

  /** What the prompt pre-fills when thinking is off. */
  protected def emptyThinking: String = "<think>\n\n</think>\n\n"

  /** The text of a question or a result as its turn repeats it. */
  protected def repeated(text: String): String

  /** The system turns, from the system messages that begin the conversation. */
  protected def systemTurns(system: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value]): PromptText

  /** A past answer with its thoughts and its calls, as far as the format repeats them.
    *
    * @param current whether it comes after the last question
    */
  protected def pastAnswer(history: RenderHistory, message: Message, current: Boolean, stableHistory: Boolean): PromptText

  override val imageMarkers: Option[Markers[String]]         = Some(Markers("<|vision_start|>", "<|vision_end|>"))
  override def startsInReasoning(thinking: Boolean): Boolean = opensReasoning && thinking

  val stops: Seq[String] = Seq("<|im_end|>", "<|endoftext|>")

  protected final def turn(role: Role, text: PromptText): PromptText = pt"<|im_start|>${template(role.tag)}\n$text<|im_end|>\n"

  protected final def signatures(tools: Seq[ujson.Value]): PromptText =
    (template("<tools>") +: tools.map(PyJson.parts(_)) :+ template("</tools>")).joined("\n")

  /** A client can write the results of tools as a user message itself. That is no new question. */
  private def asks(m: Message): Boolean =
    val text = repeated(m.content)
    m.role == Role.User && !(text.startsWith("<tool_response>") && text.endsWith("</tool_response>"))

  final override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val (system, rest) = history.messages.map(_.asSystem).span(_.role == Role.System)
    val lastQuery = rest.lastIndexWhere(asks)
    // Each group with the index of its first message.
    val groups = grouped(rest)
    val turns = groups.zip(groups.scanLeft(0)(_ + _.length)).map { (group, index) =>
      val m = group.head
      m.role match
        case Role.Tool =>
          turn(Role.User, group.map(result => pt"<tool_response>\n${result.body(repeated(result.content))}\n</tool_response>").joined("\n"))
        case Role.Assistant => turn(m.role, pastAnswer(history, m, index > lastQuery, stableHistory))
        case _              => turn(m.role, m.body(repeated(m.content)))
    }
    val opening = if !thinking then emptyThinking else if opensReasoning then "<think>\n" else ""
    systemTurns(system, thinking, tools) ++ turns.joined() ++ template("<|im_start|>assistant\n" + opening)

/** ChatML as Qwen3 uses it. With `thinking` off, the prompt already contains an empty
  * reasoning block, so the model answers directly. Calls are JSON inside `<tool_call>` tags.
  */
object Qwen3 extends JsonCalls(opensReasoning = false)

/** The Qwen3 releases that always reason. The prompt opens the reasoning block, and the
  * model only writes its end.
  */
object Qwen3Thinking extends JsonCalls(opensReasoning = true):
  override def alwaysThinks: Boolean = true

/** The Instruct releases of Qwen3 and Qwen3-VL, which never reason. The answer begins right after
  * its header, and past answers are repeated as they are.
  */
object Qwen3Instruct extends JsonCalls(opensReasoning = false, reasons = false)

/** @param reasons whether the model reasons at all. Only then does its format have a block for
  *                thoughts.
  */
sealed class JsonCalls(val opensReasoning: Boolean, reasons: Boolean = true) extends Qwen3Family:
  override protected def emptyThinking: String = if reasons then super.emptyThinking else ""
  override protected def repeated(text: String): String = text

  override val toolSyntax: Option[ToolSyntax] = Some(new ToolSyntax:
    override val jsonArguments = true
    val markers = Some(Markers("<tool_call>", "</tool_call>"))
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template("<tool_call>\n{\"name\": \"") ++ function.fold(empty)(name => caller(name) ++ template("\", \"arguments\": {"))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      Try {
        val call = BoundedJson.generated(text.trim).get
        ToolCall(call("name").str, call.obj.get("arguments").orElse(call.obj.get("parameters")).getOrElse(ujson.Obj()))
      }.toOption.filter(_.name.nonEmpty).toSeq
  )

  override protected def systemTurns(system: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value]): PromptText =
    val texts = system.map(m => m.body(m.content))
    val first = if tools.isEmpty then texts.take(1) else Seq((texts.take(1) :+ announced(tools)).joined("\n\n"))
    (first ++ texts.drop(1)).map(turn(Role.System, _)).joined()

  private def announced(tools: Seq[ujson.Value]): PromptText =
    template("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
      "You are provided with function signatures within <tools></tools> XML tags:\n") ++ signatures(tools) ++
      template("\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n" +
        "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")

  /** Thoughts are repeated only for the steps that follow the last question. */
  override protected def pastAnswer(history: RenderHistory, m: Message, current: Boolean, stableHistory: Boolean): PromptText =
    val AssistantText(reasoning, answer) = if reasons then history.splitThinking(m) else AssistantText("", m.content)
    val thoughts = trimNewlines(reasoning)
    val shown = current && thoughts.nonEmpty
    // The line breaks after a block of thoughts are the format's, not the answer's.
    val text = if shown || answer.length < m.content.length then answer.dropWhile(_ == '\n') else answer
    val block = if shown then pt"<think>\n${m.thoughts(thoughts)}\n</think>\n\n"
                else template(if stableHistory && thoughts.isEmpty then emptyThinking else "")
    val calls = m.toolCalls.map(call => pt"<tool_call>\n{\"name\": \"${call.name}\", \"arguments\": ${PyJson.parts(call.arguments)}}\n</tool_call>")
    block ++ (Seq(m.body(text)).filter(_.nonEmpty) ++ calls).joined("\n")
