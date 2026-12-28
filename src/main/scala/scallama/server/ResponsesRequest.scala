package scallama.server

import scallama.tokenizer.BoundedJson
import scallama.server.AgentHistory.ContentPiece

/** Reads a Codex Responses request into the fields of a chat request that `RequestParser`
  * reads. Those fields go through the same tool schemas, sampling ranges and media parts.
  */
private[server] object ResponsesRequest:
  extension (obj: ujson.Obj)
    private def get(name: String): Option[ujson.Value] = obj.value.get(name)

  final case class Reading(parsed: Parsed, table: Map[String, ResponsesTools.Tool])

  private type Result[A] = Either[Refusal, A]
  private def invalid(message: String): Refusal = Refusal.invalid(message)

  def parse(body: Array[Byte], parser: RequestParser, caps: AgentHistory.Capabilities): Result[Reading] =
    for
      json   <- RequestParser.document(body)
      obj    <- json.objOpt.toRight(invalid("request body must be a JSON object"))
      _      <- AgentHistory.refused(obj)
      fields <- chatFields(obj, caps)
      parsed <- parser.parse(fields._1, chat = true)
    yield Reading(parsed, fields._2)

  private def chatFields(obj: ujson.Obj, caps: AgentHistory.Capabilities): Result[(ujson.Obj, Map[String, ResponsesTools.Tool])] =
    for
      tools        <- ResponsesTools.read(obj)
      items        <- inputItems(obj, caps)
      instructions <- instructionsMessage(obj.get("instructions"))
      merged = AgentHistory.mergeLeadingSystem(instructions.toSeq ++ AgentHistory.withoutOrphans(AgentHistory.resultsBehindCalls(items)))
      _            <- Either.cond(merged.nonEmpty, (), invalid("'input' is empty"))
      reasoning    <- reasoningFields(obj.get("reasoning"))
      text         <- textFields(obj.get("text"))
      choice = tools.choice
    yield
      val chat = ujson.Obj("messages" -> ujson.Arr.from(merged))
      obj.get("model").foreach(value => chat("model") = value)
      for (name, value) <- Seq("temperature" -> obj.get("temperature"), "top_p" -> obj.get("top_p"),
          "stream" -> obj.get("stream"), "max_tokens" -> obj.get("max_output_tokens"),
          "parallel_tool_calls" -> obj.get("parallel_tool_calls")) do
        value.filterNot(_.isNull).foreach(v => chat(name) = v)
      if tools.present then chat("tools") = ujson.Arr.from(tools.chat)
      choice.foreach(value => chat("tool_choice") = value)
      reasoning.foreach((name, value) => chat(name) = value)
      text.foreach((name, value) => chat(name) = value)
      (chat, tools.table)

  private def instructionsMessage(value: Option[ujson.Value]): Result[Option[ujson.Obj]] =
    value.filterNot(_.isNull) match
      case None => Right(None)
      case Some(ujson.Str(text)) => Right(Option.when(text.nonEmpty)(ujson.Obj("role" -> "system", "content" -> text)))
      case Some(_) => Left(invalid("'instructions' must be a string"))

  private def reasoningFields(value: Option[ujson.Value]): Result[Map[String, ujson.Value]] =
    value.filterNot(_.isNull) match
      case None => Right(Map.empty)
      case Some(ujson.Obj(fields)) =>
        fields.get("effort").filterNot(_.isNull) match
          case None => Right(Map.empty)
          case Some(ujson.Str(effort)) =>
            val mapped = effort match
              case "minimal" => "low"
              case "xhigh" | "max" => "max"
              case other => other
            Right(Map("reasoning_effort" -> ujson.Str(mapped)))
          case Some(_) => Left(invalid("'reasoning.effort' must be a string"))
      case Some(_) => Left(invalid("'reasoning' must be an object"))

  private def textFields(value: Option[ujson.Value]): Result[Map[String, ujson.Value]] =
    value.filterNot(_.isNull) match
      case None => Right(Map.empty)
      case Some(ujson.Obj(fields)) =>
        fields.get("format").filterNot(_.isNull) match
          case None => Right(Map.empty)
          case Some(ujson.Obj(format)) =>
            format.get("type").flatMap(_.strOpt) match
              case Some("text") => Right(Map("response_format" -> ujson.Obj("type" -> "text")))
              case Some("json_object") => Right(Map("response_format" -> ujson.Obj("type" -> "json_object")))
              case Some("json_schema") =>
                format.get("schema").toRight(invalid("text.format.schema is required")).map { schema =>
                  val spec = ujson.Obj("name" -> format.get("name").flatMap(_.strOpt).getOrElse("response"), "schema" -> schema)
                  format.get("strict").filterNot(_.isNull).foreach(v => spec("strict") = v)
                  Map("response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> spec))
                }
              case Some(other) => Left(invalid(s"unsupported text.format.type '$other'"))
              case None => Left(invalid("text.format.type is required"))
          case Some(_) => Left(invalid("'text.format' must be an object"))
      case Some(_) => Left(invalid("'text' must be an object"))

  private enum Outcome:
    case Part(part: AgentHistory.AssistantPart)
    case Messages(messages: Seq[ujson.Obj])
    case Skipped

  private final case class Accum(messages: Vector[ujson.Obj], pending: Vector[AgentHistory.AssistantPart])

  private def inputItems(obj: ujson.Obj, caps: AgentHistory.Capabilities): Result[Vector[ujson.Obj]] =
    def flush(acc: Accum): Accum =
      if acc.pending.isEmpty then acc
      else Accum(acc.messages ++ AgentHistory.assistant(acc.pending, caps), Vector.empty)
    obj.get("input").filterNot(_.isNull) match
      case None => Left(invalid("'input' is required"))
      case Some(ujson.Str(text)) => Right(Vector(ujson.Obj("role" -> "user", "content" -> text)))
      case Some(ujson.Arr(items)) =>
        items.toSeq.zipWithIndex.foldLeft[Result[Accum]](Right(Accum(Vector.empty, Vector.empty))) { case (acc, (item, index)) =>
          acc.flatMap { state =>
            itemOutcome(item, s"input[$index]", caps).map {
              case Outcome.Part(part) => state.copy(pending = state.pending :+ part)
              case Outcome.Messages(messages) =>
                val done = flush(state)
                Accum(done.messages ++ messages, Vector.empty)
              case Outcome.Skipped => state
            }
          }
        }.map(state => flush(state).messages)
      case Some(_) => Left(invalid("'input' must be a string or a list of items"))

  private def itemOutcome(item: ujson.Value, path: String, caps: AgentHistory.Capabilities): Result[Outcome] =
    item.objOpt.toRight(invalid(s"$path must be an object")).flatMap { obj =>
      obj.get("type").filterNot(_.isNull) match
        case Some(ujson.Str(kind)) =>
          kind match
            case "message"               => messageOutcome(obj, path, caps)
            case "reasoning"             => reasoningOutcome(obj)
            case "function_call"         => callOutcome(obj, path, custom = false)
            case "custom_tool_call"      => callOutcome(obj, path, custom = true)
            case "local_shell_call"      => localShellOutcome(obj, path)
            case "function_call_output"  => outputOutcome(obj, path, caps)
            case "custom_tool_call_output" => outputOutcome(obj, path, caps)
            case "agent_message"         => agentMessageOutcome(obj, path)
            case "item_reference"        => Left(invalid("'item_reference' is not supported"))
            // `additional_tools` is skipped too: `ResponsesTools` has already read its tools.
            case _                       => Right(Outcome.Skipped)
        case Some(_) => Left(invalid(s"$path.type must be a string"))
        case None if obj.get("role").isDefined => messageOutcome(obj, path, caps)
        case None                          => Right(Outcome.Skipped)
    }

  private def messageOutcome(obj: ujson.Obj, path: String, caps: AgentHistory.Capabilities): Result[Outcome] =
    obj.get("role").flatMap(_.strOpt).toRight(invalid(s"$path.role must be a string")).flatMap {
      case "assistant" =>
        textContent(obj.get("content"), s"$path.content").map { text =>
          if obj.get("phase").flatMap(_.strOpt).contains("commentary") then
            Outcome.Part(AgentHistory.AssistantPart.Commentary(text))
          else Outcome.Part(AgentHistory.AssistantPart.Text(text))
        }
      case role @ ("user" | "system" | "developer") =>
        val content =
          if role == "user" then userContent(obj.get("content"), path, caps)
          else textContent(obj.get("content"), s"$path.content").map(ujson.Str(_))
        content.map(value => Outcome.Messages(Seq(ujson.Obj("role" -> role, "content" -> value))))
      case other => Left(invalid(s"$path.role must be user, assistant, system or developer (got '$other')"))
    }

  private def userContent(value: Option[ujson.Value], path: String, caps: AgentHistory.Capabilities): Result[ujson.Value] =
    value.filterNot(_.isNull) match
      case None => Right(ujson.Str(""))
      case Some(ujson.Str(text)) => Right(ujson.Str(text))
      case Some(ujson.Arr(parts)) => contentPieces(parts.toSeq, s"$path.content", caps).map(AgentHistory.contentValue(_, ujson.Str("")))
      case Some(_) => Left(invalid(s"$path.content must be text or a list of parts"))

  private def textContent(value: Option[ujson.Value], path: String): Result[String] =
    value.filterNot(_.isNull) match
      case None => Right("")
      case Some(ujson.Str(text)) => Right(text)
      case Some(ujson.Arr(parts)) =>
        parts.toSeq.zipWithIndex.foldLeft[Result[Vector[String]]](Right(Vector.empty)) { case (acc, (part, index)) =>
          acc.flatMap { done =>
            part.objOpt.toRight(invalid(s"$path[$index] must be an object")).map { obj =>
              obj.get("type").flatMap(_.strOpt) match
                case Some("input_text" | "output_text" | "text") => done :+ obj.get("text").flatMap(_.strOpt).getOrElse("")
                case _ => done
            }
          }
        }.map(texts => AgentHistory.text(texts))
      case Some(_) => Left(invalid(s"$path must be text or a list of parts"))

  private def contentPieces(parts: Seq[ujson.Value], path: String, caps: AgentHistory.Capabilities): Result[Vector[ContentPiece]] =
    parts.toSeq.zipWithIndex.foldLeft[Result[Vector[ContentPiece]]](Right(Vector.empty)) { case (acc, (part, index)) =>
      acc.flatMap { done =>
        part.objOpt.toRight(invalid(s"$path[$index] must be an object")).flatMap { obj =>
          val at = s"$path[$index]"
          obj.get("type").flatMap(_.strOpt) match
            case Some("input_text" | "output_text" | "text") =>
              Right(done :+ ContentPiece.Text(obj.get("text").flatMap(_.strOpt).getOrElse("")))
            case Some("input_image") => imagePart(obj, at, caps).map(done :+ _)
            case Some("input_file")  => filePart(obj, at).map(done :+ _)
            case _                   => Right(done)
        }
      }
    }.map(AgentHistory.mergeContent)

  private def imagePart(obj: ujson.Obj, path: String, caps: AgentHistory.Capabilities): Result[ContentPiece] =
    if obj.get("file_id").exists(!_.isNull) then Left(invalid("image URLs and file ids are not supported"))
    else
      def fromUrl(url: String): Result[ContentPiece] =
        val marker = scallama.Preparation.Base64Marker
        val at = url.indexOf(marker)
        if url.startsWith("data:") && at >= 0 then
          val data = url.substring(at + marker.length)
          if caps.images then Right(ContentPiece.Part(AgentHistory.imagePart(data)))
          else Right(ContentPiece.Text(AgentHistory.ImagePlaceholder))
        else Left(invalid("image URLs and file ids are not supported"))
      obj.get("image_url") match
        case Some(ujson.Str(url)) => fromUrl(url)
        case Some(ujson.Obj(fields)) => fields.get("url").flatMap(_.strOpt).map(fromUrl).getOrElse(Left(invalid("image URLs and file ids are not supported")))
        case _ => Left(invalid(s"$path.image_url is required"))

  private def filePart(obj: ujson.Obj, path: String): Result[ContentPiece] =
    if obj.get("file_id").exists(!_.isNull) || obj.get("file_url").exists(!_.isNull) then
      Left(invalid("document URLs and file ids are not supported"))
    else Right(ContentPiece.Text(AgentHistory.DocumentPlaceholder))

  private def reasoningOutcome(obj: ujson.Obj): Result[Outcome] =
    def texts(value: Option[ujson.Value], kinds: Set[String]): Vector[String] =
      value match
        case Some(ujson.Str(text)) => Vector(text)
        case Some(ujson.Arr(items)) => items.toVector.flatMap(_.objOpt.flatMap { fields =>
          val kind = fields.get("type").flatMap(_.strOpt)
          fields.get("text").flatMap(_.strOpt).filter(_ => kind.forall(kinds.contains))
        })
        case _ => Vector.empty
    val content = texts(obj.get("content"), Set("reasoning_text")).filter(_.nonEmpty)
    val summary = texts(obj.get("summary"), Set("summary_text")).filter(_.nonEmpty)
    val text = AgentHistory.text(if content.nonEmpty then content else summary)
    Right(if text.isEmpty then Outcome.Skipped else Outcome.Part(AgentHistory.AssistantPart.Reasoning(text)))

  private def callOutcome(obj: ujson.Obj, path: String, custom: Boolean): Result[Outcome] =
    for
      name <- obj.get("name").flatMap(_.strOpt).toRight(invalid(s"$path.name is required"))
      namespace = obj.get("namespace").flatMap(_.strOpt).filter(_.nonEmpty)
      modelName = namespace.fold(name)(ResponsesTools.joined(_, name))
      id = obj.get("call_id").flatMap(_.strOpt).orElse(obj.get("id").flatMap(_.strOpt))
      arguments <-
        if custom then
          obj.get("input").filterNot(_.isNull) match
            case None => Right(ujson.Obj("input" -> ujson.Str("")))
            case Some(ujson.Str(text)) => Right(ujson.Obj("input" -> ujson.Str(text)))
            case Some(_) => Left(invalid(s"$path.input must be a string"))
        else parseArguments(obj.get("arguments"), s"$path.arguments")
    yield Outcome.Part(AgentHistory.AssistantPart.Call(id, modelName, arguments))

  private def localShellOutcome(obj: ujson.Obj, path: String): Result[Outcome] =
    val id = obj.get("call_id").flatMap(_.strOpt).orElse(obj.get("id").flatMap(_.strOpt))
    parseArguments(obj.get("action"), s"$path.action").map(arguments =>
      Outcome.Part(AgentHistory.AssistantPart.Call(id, "local_shell", arguments)))

  private def parseArguments(value: Option[ujson.Value], path: String): Result[ujson.Value] = value match
    case None | Some(ujson.Null) => Right(ujson.Obj())
    case Some(obj: ujson.Obj) => Right(obj)
    case Some(ujson.Str(text)) =>
      if text.isEmpty then Right(ujson.Obj())
      else if text.isBlank then Right(RequestParser.EncodedArguments(text, ujson.Obj()))
      else BoundedJson.read(text, BoundedJson.depth) match
        case Right(obj: ujson.Obj) => Right(RequestParser.EncodedArguments(text, obj))
        case Left(BoundedJson.Problem.TooDeep(inner, limit)) => Left(RequestParser.tooDeep(path, inner, limit))
        case _ => Right(RequestParser.EncodedArguments(text, ujson.Obj("unparsed" -> text)))
    case Some(other) => Right(AgentHistory.arguments(Some(other)))

  private def outputOutcome(obj: ujson.Obj, path: String, caps: AgentHistory.Capabilities): Result[Outcome] =
    val id = obj.get("call_id").flatMap(_.strOpt).orElse(obj.get("id").flatMap(_.strOpt))
    id.toRight(invalid(s"$path.call_id is required")).flatMap { callId =>
      toolContent(obj.get("output"), path, caps).map(content => Outcome.Messages(Seq(AgentHistory.toolMessage(callId, content))))
    }

  private def toolContent(value: Option[ujson.Value], path: String, caps: AgentHistory.Capabilities): Result[ujson.Value] =
    value.filterNot(_.isNull) match
      case None => Right(ujson.Str(""))
      case Some(ujson.Str(text)) => Right(ujson.Str(text))
      case Some(ujson.Arr(parts)) => contentPieces(parts.toSeq, s"$path.output", caps).map(AgentHistory.contentValue(_, ujson.Str("")))
      case Some(other) => Right(other)

  private def agentMessageOutcome(obj: ujson.Obj, path: String): Result[Outcome] =
    val value = obj.get("content").orElse(obj.get("text")).orElse(obj.get("message"))
    textContent(value, s"$path.content").map(text => Outcome.Messages(Seq(ujson.Obj("role" -> "user", "content" -> text))))
