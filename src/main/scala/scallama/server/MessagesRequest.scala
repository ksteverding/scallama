package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.util.Base64
import scallama.{Prompt, traverse}
import scallama.tokenizer.{HistoryJson, ResponseReader}
import scallama.server.AgentHistory.{AssistantPart, Capabilities, ContentPiece, chatEffort, chatMessage}
import scallama.server.JsonFields.{Result, refuse}
import scallama.server.Refusal.invalid
import scala.util.Try

/** Reads a Messages request from Claude Code and turns it into the fields of a chat
  * request that `RequestParser` reads. It uses the same tool schemas, sampling ranges
  * and media parts.
  */
private[server] object MessagesRequest:
  /** @param deferred tools the conversation has not loaded, so the prompt does not have them */
  final case class Reading(parsed: Parsed, display: Option[String], deferred: Seq[ujson.Value]):
    /** The reader of the answer knows the types of a deferred tool's arguments too. */
    def reader(of: Prompt.Chat => ResponseReader): Prompt.Chat => ResponseReader =
      chat => of(if chat.tools.isEmpty then chat else chat.copy(tools = chat.tools ++ deferred))

  def parse(body: Array[Byte], parser: RequestParser, caps: Capabilities): Result[Reading] =
    for
      json    <- RequestParser.document(body)
      request <- JsonFields.request(json)
      _       <- AgentHistory.refused(request.json)
      tools   <- readTools(request).map(_.load(references(request)))
      chat    <- chatFields(request, tools, caps)
      parsed  <- parser.parse(chat, chat = true)
    yield Reading(parsed, request.inner("thinking").flatMap(_.text("display")), tools.deferred.values.toSeq)

  // Tools

  /** One entry of `tools`: written into the prompt, not loaded yet, or run by a server and so not by the client. */
  private enum Offered:
    case Written(tool: ujson.Value)
    case Deferred(name: String, tool: ujson.Value)
    case Served(name: Option[String])

  private final case class Tools(written: Vector[ujson.Value], deferred: Map[String, ujson.Value], served: Set[String]):
    def isEmpty: Boolean = written.isEmpty && deferred.isEmpty

    /** A loaded tool comes after the others, so the text before it stays the same. Its definition has to be
      * among the tools: if only the result that loaded it has it, Qwen3.5 asks for the tool again and
      * again and does not call it.
      */
    def load(names: Seq[String]): Tools = copy(written = written ++ names.flatMap(deferred.get), deferred = deferred -- names)

  /** The names of the tools loaded by tool results in the history, in the order the results name them. */
  private def references(request: JsonFields): Seq[String] =
    (for
      message   <- request.objects("messages")
      result    <- message.objects("content")
      reference <- result.objects("content") if reference.text("type").contains("tool_reference")
      name      <- reference.text("tool_name")
    yield name).distinct

  private def readTools(request: JsonFields): Result[Tools] =
    for
      items   <- request.list("tools").map(_.getOrElse(Nil))
      offered <- items.zipWithIndex.traverse((item, index) => offeredTool(item, index))
      tools = Tools(
        written = offered.collect { case Offered.Written(tool) => tool },
        deferred = offered.collect { case Offered.Deferred(name, tool) => name -> tool }.toMap,
        served = offered.collect { case Offered.Served(Some(name)) => name }.toSet,
      )
      _ <- Either.cond(items.isEmpty || !tools.isEmpty, (),
        invalid("the request offers only tools a server would run, so no tool is left for the model"))
    yield tools

  private def offeredTool(item: ujson.Value, index: Int): Result[Offered] =
    for
      tool <- JsonFields.required(item, s"tools[$index]")
      name <- tool.string("name")
      kind <- tool.string("type")
      offered <- kind match
        case Some(typed) if Seq("bash_", "text_editor_", "memory_").exists(typed.startsWith) =>
          refuse(s"the typed client tool '${name.getOrElse(typed)}' is not supported in this version")
        case None | Some("custom") => name.toRight(invalid(s"${tool.path} needs a function name")).flatMap(clientTool(tool, _))
        case Some(_)               => Right(Offered.Served(name))
    yield offered

  private def clientTool(tool: JsonFields, name: String): Result[Offered] =
    for
      description <- tool.string("description")
      schema      <- tool.fields("input_schema")
      strict      <- tool.boolean("strict")
      defer       <- tool.boolean("defer_loading")
    yield
      val function = ujson.Obj("name" -> name)
      description.foreach(function("description") = _)
      schema.foreach(fields => function("parameters") = fields.json)
      strict.foreach(function("strict") = _)
      val chat = ujson.Obj("type" -> "function", "function" -> function)
      if defer.contains(true) then Offered.Deferred(name, chat) else Offered.Written(chat)

  // The chat request

  private def chatFields(request: JsonFields, tools: Tools, caps: Capabilities): Result[ujson.Obj] =
    for
      items    <- request.list("messages").flatMap(_.toRight(invalid("'messages' is required")))
      messages <- items.zipWithIndex.traverse((item, index) => message(item, index, caps)).map(_.flatten)
      system   <- systemText(request, "system")
      leading = Option.when(system.nonEmpty)(chatMessage("system", system))
      history = AgentHistory.withoutOrphans(AgentHistory.resultsBehindCalls(messages))
      merged = AgentHistory.mergeLeadingSystem(leading.toSeq ++ history)
      _        <- Either.cond(merged.nonEmpty, (), invalid("'messages' is empty"))
      thinking <- thinkingField(request)
      output   <- outputFields(request)
      choice   <- choiceField(request, tools)
    yield
      val chat = ujson.Obj("messages" -> ujson.Arr.from(merged))
      request.raw("model").foreach(chat("model") = _)
      for name <- Seq("temperature", "top_p", "top_k", "stream", "max_tokens") do request.get(name).foreach(chat(name) = _)
      request.get("stop_sequences").foreach(chat("stop") = _)
      if tools.written.nonEmpty then chat("tools") = ujson.Arr.from(tools.written)
      choice.tool.foreach(chat("tool_choice") = _)
      choice.parallel.foreach(chat("parallel_tool_calls") = _)
      // An answer in JSON is written without a thought before it.
      (if output.isJson then Some(false) else thinking).foreach(chat("think") = _)
      output.effort.foreach(chat("reasoning_effort") = _)
      output.format.foreach(chat("response_format") = _)
      chat

  private def thinkingField(request: JsonFields): Result[Option[Boolean]] =
    request.within("thinking") { thinking =>
      thinking.text("type") match
        case Some("disabled")                               => Right(Some(false))
        case Some("enabled" | "adaptive" | "between_tools") => Right(Some(true))
        case Some(other) => refuse(s"'thinking.type' must be disabled, enabled, adaptive or between_tools (got '$other')")
        case None        => refuse("'thinking.type' is required")
    }

  private final case class Output(effort: Option[String] = None, format: Option[ujson.Obj] = None):
    def isJson: Boolean = format.exists(_("type").str != "text")

  private def outputFields(request: JsonFields): Result[Output] =
    request.fields("output_config").flatMap(_.fold(Right(Output())) { config =>
      for
        effort <- config.string("effort")
        format <- config.within("format")(answerFormat(_).map(Some(_)))
      yield Output(effort.map(chatEffort), format)
    })

  private def answerFormat(format: JsonFields): Result[ujson.Obj] = format.text("type") match
    case Some("json_schema") =>
      format.raw("schema").toRight(invalid("output_config.format.schema is required")).map { schema =>
        ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "response", "schema" -> schema))
      }
    case Some(kind @ ("json_object" | "text")) => Right(ujson.Obj("type" -> kind))
    case Some(other) => refuse(s"unsupported output_config.format.type '$other'")
    case None        => refuse("output_config.format.type is required")

  private final case class Choice(tool: Option[ujson.Value] = None, parallel: Option[Boolean] = None)

  private def choiceField(request: JsonFields, tools: Tools): Result[Choice] =
    request.fields("tool_choice").flatMap(_.fold(Right(Choice())) { choice =>
      for
        kind   <- choice.string("type").flatMap(_.toRight(invalid("'tool_choice.type' is required")))
        single <- choice.boolean("disable_parallel_tool_use")
        parallel = single.map(!_)
        chosen <- kind match
          case "auto" | "none" => Right(Choice(Some(ujson.Str(kind)), parallel))
          // Parallel calls are the default of this protocol unless the client turns them off.
          case "any"  => Right(Choice(Some(ujson.Str("required")), parallel.orElse(Some(true))))
          case "tool" => namedTool(choice, tools).map(tool => Choice(Some(tool), parallel))
          case other  => refuse(s"'tool_choice.type' must be auto, any, none or tool (got '$other')")
      yield chosen
    })

  private def namedTool(choice: JsonFields, tools: Tools): Result[ujson.Obj] =
    for
      name <- choice.text("name").toRight(invalid("'tool_choice.name' is required for type 'tool'"))
      _    <- Either.cond(!tools.served(name), (), invalid(s"tool_choice names '$name', a tool a server would run"))
    yield ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name))

  // Messages

  private def message(item: ujson.Value, index: Int, caps: Capabilities): Result[Seq[ujson.Obj]] =
    for
      message <- JsonFields.required(item, s"messages[$index]")
      role    <- message.text("role").toRight(invalid(s"${message.at("role")} must be a string"))
      read <- role match
        case "system" | "developer" => systemText(message, "content").map(text => Seq(chatMessage(role, text)))
        case "user"      => userMessage(message, caps)
        case "assistant" => assistantMessage(message, caps)
        case other       => refuse(s"${message.at("role")} must be user, assistant or system (got '$other')")
    yield read

  private def systemText(owner: JsonFields, name: String): Result[String] = owner.get(name) match
    case None                  => Right("")
    case Some(ujson.Str(text)) => Right(stripAttribution(text))
    case Some(_: ujson.Arr) =>
      val texts = owner.objects(name).filter(_.text("type").contains("text")).flatMap(_.text("text"))
      Right(AgentHistory.text(texts.map(stripAttribution).filter(_.nonEmpty)))
    case Some(_) => refuse(s"'${owner.at(name)}' must be text or a list of text blocks")

  /** Claude Code puts a line for its billing before the system text. It is no part of the prompt. */
  private def stripAttribution(text: String): String =
    if text.startsWith("x-anthropic-billing-header:") then text.dropWhile(_ != '\n').stripPrefix("\n").stripPrefix("\n")
    else text

  private def notBlocks(message: JsonFields): Result[Nothing] = refuse(s"${message.at("content")} must be text or a list of blocks")

  private def userMessage(message: JsonFields, caps: Capabilities): Result[Seq[ujson.Obj]] = message.get("content") match
    case None                  => Right(Seq(ujson.Obj("role" -> "user")))
    case Some(ujson.Str(text)) => Right(Seq(chatMessage("user", text)))
    case Some(_: ujson.Arr) =>
      message.objects("content").traverse(userBlock(_, caps)).map { blocks =>
        val (results, pieces) = blocks.flatten.partitionMap(identity)
        val user = pieces match
          case Vector() if results.nonEmpty => None
          case _                            => Some(chatMessage("user", AgentHistory.contentValue(AgentHistory.mergeContent(pieces), empty = ujson.Arr())))
        results ++ user
      }
    case Some(_) => notBlocks(message)

  /** The result of a tool, which becomes a message of its own, or a piece of what the user says. */
  private def userBlock(block: JsonFields, caps: Capabilities): Result[Option[Either[ujson.Obj, ContentPiece]]] =
    if block.text("type").contains("tool_result") then toolResult(block, caps).map(result => Some(Left(result)))
    else contentPiece(block, caps).map(_.map(Right(_)))

  /** Text, an image or a document; nothing for a block of another kind. */
  private def contentPiece(block: JsonFields, caps: Capabilities): Result[Option[ContentPiece]] = block.text("type") match
    case Some("text")     => Right(Some(ContentPiece.Text(block.text("text").getOrElse(""))))
    case Some("image")    => imageBlock(block, caps).map(Some(_))
    case Some("document") => documentBlock(block).map(Some(_))
    case _                => Right(None)

  private def assistantMessage(message: JsonFields, caps: Capabilities): Result[Seq[ujson.Obj]] = message.get("content") match
    case None                  => Right(Nil)
    case Some(ujson.Str(text)) => Right(Seq(chatMessage("assistant", text)))
    case Some(_: ujson.Arr) =>
      message.objects("content").traverse(assistantPart).map(parts => AgentHistory.assistant(parts.flatten, caps))
    case Some(_) => notBlocks(message)

  /** Nothing for a thought the client may not read, and for calls and results of a server's tools. */
  private def assistantPart(block: JsonFields): Result[Option[AssistantPart]] = block.text("type") match
    case Some("thinking") => Right(Some(AssistantPart.Reasoning(thinkingText(block))))
    case Some("text")     => Right(Some(AssistantPart.Text(block.text("text").getOrElse(""))))
    case Some("tool_use") =>
      block.text("name").toRight(invalid(s"${block.at("name")} is required"))
        .map(name => Some(AssistantPart.Call(block.text("id"), name, AgentHistory.arguments(block.raw("input")))))
    case _ => Right(None)

  /** The thought, or, where the client got none to show, the one this server put into the signature. */
  private def thinkingText(block: JsonFields): String =
    def signed = block.text("signature")
      .flatMap(signature => Try(new String(Base64.getDecoder.decode(signature), UTF_8)).toOption)
      .filterNot(_.contains('\uFFFD'))
    block.text("thinking").filter(_.nonEmpty).orElse(signed).getOrElse("")

  private def sourceOf(block: JsonFields): Result[JsonFields] =
    block.inner("source").toRight(invalid(s"${block.at("source")} is required"))

  private def imageBlock(block: JsonFields, caps: Capabilities): Result[ContentPiece] =
    sourceOf(block).flatMap { source =>
      source.text("type") match
        case Some("base64") =>
          source.text("data").toRight(invalid(s"${source.at("data")} is required")).map(AgentHistory.imagePiece(_, caps))
        case Some("url" | "file") => refuse("image URLs and file ids are not supported")
        case _                    => refuse(s"${source.at("type")} must be base64")
    }

  private def documentBlock(block: JsonFields): Result[ContentPiece] =
    sourceOf(block).flatMap { source =>
      source.text("type") match
        case Some("text")         => Right(ContentPiece.Text(source.text("data").getOrElse("")))
        case Some("url" | "file") => refuse("document URLs and file ids are not supported")
        case _                    => Right(ContentPiece.Text(AgentHistory.DocumentPlaceholder))
    }

  private def toolResult(block: JsonFields, caps: Capabilities): Result[ujson.Obj] =
    for
      id <- block.text("tool_use_id").toRight(invalid(s"${block.at("tool_use_id")} is required"))
      prefix = if block.raw("is_error").contains(ujson.True) then "Error: " else ""
      content <- toolResultContent(block, prefix, caps)
    yield AgentHistory.toolMessage(id, content)

  private def toolResultContent(result: JsonFields, prefix: String, caps: Capabilities): Result[ujson.Value] = result.get("content") match
    case None                  => Right(ujson.Str(prefix))
    case Some(ujson.Str(text)) => Right(ujson.Str(prefix + text))
    case Some(_: ujson.Arr) =>
      result.objects("content").traverse(resultPiece(_, caps)).map { pieces =>
        val merged = AgentHistory.mergeContent(pieces.flatten)
        val texts  = merged.collect { case ContentPiece.Text(text) => text }
        if texts.size == merged.size then ujson.Str(prefix + texts.mkString)
        else
          val parts = merged.map {
            case ContentPiece.Text(text) => AgentHistory.textPart(text)
            case ContentPiece.Part(part) => part
          }
          ujson.Arr.from(Option.when(prefix.nonEmpty)(AgentHistory.textPart(prefix)) ++ parts)
      }
    case Some(other) => Right(ujson.Str(prefix + HistoryJson.compact(other)))

  private def resultPiece(block: JsonFields, caps: Capabilities): Result[Option[ContentPiece]] =
    if block.text("type").contains("tool_reference") then
      Right(block.text("tool_name").map(name => ContentPiece.Text(s"$name is loaded and can be called now.")))
    else contentPiece(block, caps)
