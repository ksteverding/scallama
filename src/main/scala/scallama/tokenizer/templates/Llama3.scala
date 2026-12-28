package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale

/** The header format of Llama 3. With tools, the functions are listed in the first user
  * message. A call is a message that consists of a JSON object. Several calls are objects
  * joined by `"; "`.
  */
object Llama3 extends Llama3Format(() => LocalDate.now())

private[tokenizer] class Llama3Format(today: () => LocalDate) extends ChatTemplate:
  val stops: Seq[String] = Seq("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>")

  override val toolSyntax: Option[ToolSyntax] = Some(new ToolSyntax:
    override val jsonArguments = true
    val markers = None
    def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
      template("{\"name\": \"") ++ function.fold(empty)(name => caller(name) ++ template("\", \"parameters\": {"))
    def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
      JsonToolStream.bufferedLlama(text)
  )

  private def header(role: String) = s"<|start_header_id|>$role<|end_header_id|>\n\n"

  private val Guidance =
    "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n" +
      "Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n"

  private val AutomaticGuidance =
    "Answer the user directly in plain text whenever you can. If the user asks you to answer without a tool, answer directly. " +
      "Use a function only when you need its result to answer. If a tool has already returned the requested answer, " +
      "use the result to answer the user in plain text. Do not call the function again for that result.\n\n" +
      "When calling a function, respond with one JSON object in the format {\"name\": function name, \"parameters\": dictionary of argument names and values}.\n\n"

  private val UserFirst = "with tools, the conversation must start with a user message"

  /** The messages after a system message at the head. */
  private def afterSystem(messages: Seq[Message]): Seq[Message] =
    messages.drop(messages.headOption.count(m => m.role == Role.System || m.role == Role.Developer))

  override def unfit(messages: Seq[Message], tools: Seq[ujson.Value]): Option[String] =
    Option.when(tools.nonEmpty && !afterSystem(messages).headOption.exists(_.role == Role.User))(UserFirst)

  override def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    renderWith(messages, tools, automatic = false)

  override def renderAutomaticParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    renderWith(messages, tools, automatic = true)

  private def renderWith(incoming: Seq[Message], tools: Seq[ujson.Value], automatic: Boolean): PromptText =
    val messages = incoming.map(_.asSystem)
    val sb = PromptBuilder()
    // A final tool_choice=none removes the offers, but the ipython results still belong
    // to the tool environment. Keep its native heading and do not advertise functions.
    val resultTurn = tools.isEmpty && messages.lastOption.exists(_.role == Role.Tool)
    // The native template can list tools in the system turn or in the first user turn.
    // Automatic choice uses the system placement, so the user's own request stays intact.
    val body =
      if tools.isEmpty && !resultTurn then messages
      else
        val (system, rest) = messages.headOption match
          case Some(m) if m.role == Role.System => (m.body(m.content.trim), messages.tail)
          case _                                      => (empty, messages)
        val date = today().format(DateTimeFormatter.ofPattern("dd MMM yyyy", Locale.ENGLISH))
        sb ++= header("system") ++= s"Environment: ipython\nCutting Knowledge Date: December 2023\nToday Date: $date\n\n"
        def definitions(guidance: String): Unit =
          sb ++= guidance
          tools.foreach { tool =>
            sb.add(PyJson.parts(tool, indent = Some(4)))
            sb ++= "\n\n"
          }
        if automatic && tools.nonEmpty then definitions(AutomaticGuidance)
        sb.add(system)
        sb ++= "<|eot_id|>"
        if resultTurn then rest
        else rest.headOption match
          case Some(first) if first.role == Role.User =>
            sb ++= header("user")
            if !automatic then definitions(Guidance)
            sb.add(first.body(first.content.trim))
            sb ++= "<|eot_id|>"
            rest.tail
          case _ => throw IllegalArgumentException(UserFirst)
    body.foreach { m =>
      m.role match
        case Role.Tool =>
          // Meta's ipython/tool turn applies tojson to the content. A string is iterable in
          // Jinja, so a string result is written as a JSON string in every case, whether
          // tools are offered or not.
          sb ++= header("ipython")
          sb.add(m.body(PyJson.render(ujson.Str(m.content))))
          sb ++= "<|eot_id|>"
        case Role.Assistant if m.toolCalls.nonEmpty =>
          // Several calls are written as the model writes them: objects joined by `"; "`,
          // which `parse` reads back. Meta's own template refuses more than one call.
          sb ++= header("assistant")
          m.toolCalls.zipWithIndex.foreach { (call, i) =>
            if i > 0 then sb ++= "; "
            sb ++= "{\"name\": \""
            sb.call(call.name)
            sb ++= "\", \"parameters\": "
            sb.add(PyJson.parts(call.arguments, None, HistoryJson.scalar))
            sb ++= "}"
          }
          sb ++= "<|eot_id|>"
        case _ =>
          sb ++= header(m.role.tag)
          sb.add(m.body(m.content.trim))
          sb ++= "<|eot_id|>"
    }
    sb ++= header("assistant")
    sb.text
