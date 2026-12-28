package scallama.server

import scallama.{Preparation, traverse}
import scallama.tokenizer.BoundedJson
import scallama.server.AgentHistory.{AssistantPart, Capabilities, ContentPiece, chatEffort, chatMessage}
import scallama.server.JsonFields.{Result, refuse}
import scallama.server.Refusal.invalid

/** Reads a Codex Responses request into the fields of a chat request that `RequestParser`
  * reads. Those fields go through the same tool schemas, sampling ranges and media parts.
  */
private[server] object ResponsesRequest:
  final case class Reading(parsed: Parsed, table: Map[String, ResponsesTools.Tool])

  def parse(body: Array[Byte], parser: RequestParser, caps: Capabilities): Result[Reading] =
    for
      json    <- RequestParser.document(body)
      request <- JsonFields.request(json)
      _       <- AgentHistory.refused(request.json)
      tools   <- ResponsesTools.read(request)
      chat    <- chatFields(request, tools, caps)
      parsed  <- parser.parse(chat, chat = true)
    yield Reading(parsed, tools.table)

  // The chat request

  private def chatFields(request: JsonFields, tools: ResponsesTools.Offer, caps: Capabilities): Result[ujson.Obj] =
    for
      messages     <- inputMessages(request, caps)
      instructions <- request.string("instructions").map(_.filter(_.nonEmpty))
      leading = instructions.map(chatMessage("system", _))
      history = AgentHistory.withoutOrphans(AgentHistory.resultsBehindCalls(messages))
      merged = AgentHistory.mergeLeadingSystem(leading.toSeq ++ history)
      _            <- Either.cond(merged.nonEmpty, (), invalid("'input' is empty"))
      effort       <- request.within("reasoning")(_.string("effort"))
      format       <- request.within("text")(_.within("format")(chatFormat(_).map(Some(_))))
    yield
      val chat = ujson.Obj("messages" -> ujson.Arr.from(merged))
      request.raw("model").foreach(chat("model") = _)
      for name <- Seq("temperature", "top_p", "stream", "parallel_tool_calls") do request.get(name).foreach(chat(name) = _)
      request.get("max_output_tokens").foreach(chat("max_tokens") = _)
      if tools.present then chat("tools") = ujson.Arr.from(tools.chat)
      tools.choice.foreach(chat("tool_choice") = _)
      effort.foreach(sent => chat("reasoning_effort") = chatEffort(sent))
      format.foreach(chat("response_format") = _)
      chat

  private def chatFormat(format: JsonFields): Result[ujson.Obj] = format.text("type") match
    case Some(kind @ ("text" | "json_object")) => Right(ujson.Obj("type" -> kind))
    case Some("json_schema") =>
      format.raw("schema").toRight(invalid("text.format.schema is required")).map { schema =>
        val spec = ujson.Obj("name" -> format.text("name").getOrElse("response"), "schema" -> schema)
        format.get("strict").foreach(spec("strict") = _)
        ujson.Obj("type" -> "json_schema", "json_schema" -> spec)
      }
    case Some(other) => refuse(s"unsupported text.format.type '$other'")
    case None        => refuse("text.format.type is required")

  // The items of `input`

  /** What an item adds to the chat: a message, or a part of the assistant message that its neighbours belong to as well. */
  private enum Entry:
    case Message(message: ujson.Obj)
    case Part(part: AssistantPart)

  private def inputMessages(request: JsonFields, caps: Capabilities): Result[Vector[ujson.Obj]] = request.get("input") match
    case None                   => refuse("'input' is required")
    case Some(ujson.Str(text))  => Right(Vector(chatMessage("user", text)))
    case Some(ujson.Arr(items)) => eachObject(items, "input")(entry(_, caps)).map(entries => messages(entries.flatten, caps))
    case Some(_)                => refuse("'input' must be a string or a list of items")

  /** Neighbouring parts of an assistant's answer become its messages, and a message ends such a group. */
  private def messages(entries: Vector[Entry], caps: Capabilities): Vector[ujson.Obj] =
    def answer(parts: Vector[AssistantPart]) = if parts.isEmpty then Nil else AgentHistory.assistant(parts, caps)
    val (done, open) = entries.foldLeft((Vector.empty[ujson.Obj], Vector.empty[AssistantPart])) {
      case ((done, open), Entry.Part(part))       => (done, open :+ part)
      case ((done, open), Entry.Message(message)) => (done ++ answer(open) :+ message, Vector.empty)
    }
    done ++ answer(open)

  /** Reads the items of a list in order. An item that is no object is refused. */
  private def eachObject[A](items: Iterable[ujson.Value], path: String)(read: JsonFields => Result[A]): Result[Vector[A]] =
    items.zipWithIndex.traverse((item, index) => JsonFields.required(item, s"$path[$index]").flatMap(read))

  /** Nothing for an item that has no place in the prompt. */
  private def entry(item: JsonFields, caps: Capabilities): Result[Option[Entry]] = item.get("type") match
    case Some(ujson.Str("reasoning"))        => Right(reasoning(item).map(Entry.Part(_)))
    case Some(ujson.Str("message"))          => message(item, caps).map(Some(_))
    case Some(ujson.Str("function_call"))    => call(item, arguments(item, "arguments")).map(Some(_))
    case Some(ujson.Str("custom_tool_call")) => call(item, customInput(item)).map(Some(_))
    case Some(ujson.Str("local_shell_call")) =>
      arguments(item, "action").map(action => Some(Entry.Part(AssistantPart.Call(callId(item), "local_shell", action))))
    case Some(ujson.Str("function_call_output" | "custom_tool_call_output")) => toolResult(item, caps).map(Some(_))
    case Some(ujson.Str("agent_message"))  => agentMessage(item).map(Some(_))
    case Some(ujson.Str("item_reference")) => refuse("'item_reference' is not supported")
    // `additional_tools` has no place here either: `ResponsesTools` has already read its tools.
    case Some(ujson.Str(_))                 => Right(None)
    case Some(_)                            => refuse(s"${item.at("type")} must be a string")
    case None if item.raw("role").isDefined => message(item, caps).map(Some(_))
    case None                               => Right(None)

  private def message(item: JsonFields, caps: Capabilities): Result[Entry] =
    item.text("role").toRight(invalid(s"${item.at("role")} must be a string")).flatMap {
      case "assistant" =>
        textContent(item.raw("content"), item.at("content")).map { text =>
          Entry.Part(if item.text("phase").contains("commentary") then AssistantPart.Commentary(text) else AssistantPart.Text(text))
        }
      case "user" =>
        content(item, "content", caps)(_ => refuse(s"${item.at("content")} must be text or a list of parts"))
          .map(value => Entry.Message(chatMessage("user", value)))
      case role @ ("system" | "developer") =>
        textContent(item.raw("content"), item.at("content")).map(text => Entry.Message(chatMessage(role, text)))
      case other => refuse(s"${item.at("role")} must be user, assistant, system or developer (got '$other')")
    }

  private def agentMessage(item: JsonFields): Result[Entry] =
    val said = item.raw("content").orElse(item.raw("text")).orElse(item.raw("message"))
    textContent(said, item.at("content")).map(text => Entry.Message(chatMessage("user", text)))

  /** The thought in full, or its summary where the item has no more. */
  private def reasoning(item: JsonFields): Option[AssistantPart] =
    def texts(name: String, kind: String): Seq[String] =
      val found = item.raw(name) match
        case Some(ujson.Str(text)) => Seq(text)
        case _                     => item.objects(name).filter(_.text("type").forall(_ == kind)).flatMap(_.text("text"))
      found.filter(_.nonEmpty)
    val content = texts("content", "reasoning_text")
    val thought = if content.nonEmpty then content else texts("summary", "summary_text")
    Option.when(thought.nonEmpty)(AssistantPart.Reasoning(AgentHistory.text(thought)))

  // Calls and their results

  private def callId(item: JsonFields): Option[String] = item.text("call_id").orElse(item.text("id"))

  private def call(item: JsonFields, arguments: => Result[ujson.Value]): Result[Entry] =
    for
      name <- item.text("name").toRight(invalid(s"${item.at("name")} is required"))
      seen = item.text("namespace").filter(_.nonEmpty).fold(name)(ResponsesTools.joined(_, name))
      read <- arguments
    yield Entry.Part(AssistantPart.Call(callId(item), seen, read))

  private def customInput(item: JsonFields): Result[ujson.Value] = item.get("input") match
    case None                  => Right(ujson.Obj("input" -> ""))
    case Some(ujson.Str(text)) => Right(ujson.Obj("input" -> text))
    case Some(_)               => refuse(s"${item.at("input")} must be a string")

  private def arguments(item: JsonFields, name: String): Result[ujson.Value] = item.get(name) match
    case None | Some(ujson.Str(""))            => Right(ujson.Obj())
    case Some(ujson.Str(text)) if text.isBlank => Right(RequestParser.EncodedArguments(text, ujson.Obj()))
    case Some(ujson.Str(text)) =>
      BoundedJson.read(text, BoundedJson.depth) match
        case Right(fields: ujson.Obj)                        => Right(RequestParser.EncodedArguments(text, fields))
        case Left(BoundedJson.Problem.TooDeep(inner, limit)) => Left(RequestParser.tooDeep(item.at(name), inner, limit))
        case _ => Right(RequestParser.EncodedArguments(text, ujson.Obj("unparsed" -> text)))
    case value => Right(AgentHistory.arguments(value))

  private def toolResult(item: JsonFields, caps: Capabilities): Result[Entry] =
    for
      id     <- callId(item).toRight(invalid(s"${item.at("call_id")} is required"))
      output <- content(item, "output", caps)(Right(_))
    yield Entry.Message(AgentHistory.toolMessage(id, output))

  // Content

  private def isText(part: JsonFields): Boolean = part.text("type").exists(Set("input_text", "output_text", "text"))

  /** The text parts of a content; parts of other kinds are left out. */
  private def textContent(value: Option[ujson.Value], path: String): Result[String] = value match
    case None | Some(ujson.Null) => Right("")
    case Some(ujson.Str(text))   => Right(text)
    case Some(ujson.Arr(parts)) =>
      eachObject(parts, path)(part => Right(Option.when(isText(part))(part.text("text").getOrElse("")))).map(texts => AgentHistory.text(texts.flatten))
    case Some(_) => refuse(s"$path must be text or a list of parts")

  /** The field `name` as the content of a chat message, with its images and files. `other` reads a value of another type. */
  private def content(owner: JsonFields, name: String, caps: Capabilities)(other: ujson.Value => Result[ujson.Value]): Result[ujson.Value] =
    owner.get(name) match
      case None                    => Right(ujson.Str(""))
      case Some(text: ujson.Str)   => Right(text)
      case Some(ujson.Arr(parts)) =>
        eachObject(parts, owner.at(name))(contentPiece(_, caps))
          .map(pieces => AgentHistory.contentValue(AgentHistory.mergeContent(pieces.flatten), empty = ujson.Str("")))
      case Some(value) => other(value)

  /** Text, an image or a file; nothing for a part of another kind. */
  private def contentPiece(part: JsonFields, caps: Capabilities): Result[Option[ContentPiece]] = part.text("type") match
    case Some("input_image") => image(part, caps).map(Some(_))
    case Some("input_file")  => file(part).map(Some(_))
    case _                   => Right(Option.when(isText(part))(ContentPiece.Text(part.text("text").getOrElse(""))))

  private def image(part: JsonFields, caps: Capabilities): Result[ContentPiece] =
    def fromUrl(url: String): Option[ContentPiece] =
      Preparation.base64Start(url).map(at => AgentHistory.imagePiece(url.substring(at), caps))
    val read = part.raw("image_url") match
      case _ if part.get("file_id").isDefined => Right(None)
      case Some(ujson.Str(url))               => Right(fromUrl(url))
      case Some(_: ujson.Obj)                 => Right(part.inner("image_url").flatMap(_.text("url")).flatMap(fromUrl))
      case _                                  => refuse(s"${part.at("image_url")} is required")
    read.flatMap(_.toRight(invalid("image URLs and file ids are not supported")))

  private def file(part: JsonFields): Result[ContentPiece] =
    Either.cond(part.get("file_id").isEmpty && part.get("file_url").isEmpty, ContentPiece.Text(AgentHistory.DocumentPlaceholder),
      invalid("document URLs and file ids are not supported"))
