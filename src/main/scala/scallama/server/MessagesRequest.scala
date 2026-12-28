package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.util.Base64
import scallama.Prompt
import scallama.tokenizer.{HistoryJson, ResponseReader}
import scallama.server.AgentHistory.ContentPiece
import scala.util.Try

/** Reads a Messages request from Claude Code and turns it into the fields of a chat
  * request that `RequestParser` reads. It uses the same tool schemas, sampling ranges
  * and media parts.
  */
private[server] object MessagesRequest:
  extension (obj: ujson.Obj)
    private def get(name: String): Option[ujson.Value] = obj.value.get(name)

  /** @param deferred tools the conversation has not loaded, so the prompt does not have them */
  final case class Reading(parsed: Parsed, display: Option[String], deferred: Seq[ujson.Value]):
    /** The reader of the answer knows the types of a deferred tool's arguments too. */
    def reader(of: Prompt.Chat => ResponseReader): Prompt.Chat => ResponseReader =
      chat => of(if chat.tools.isEmpty then chat else chat.copy(tools = chat.tools ++ deferred))

  private type Result[A] = Either[Refusal, A]
  private def invalid(message: String): Refusal = Refusal.invalid(message)

  private def optionalString(obj: ujson.Obj, name: String, path: String): Result[Option[String]] =
    obj.get(name).filterNot(_.isNull) match
      case None => Right(None)
      case Some(ujson.Str(value)) => Right(Some(value))
      case Some(_) => Left(invalid(s"'$path' must be a string"))

  private def optionalBoolean(obj: ujson.Obj, name: String, path: String): Result[Option[Boolean]] =
    obj.get(name).filterNot(_.isNull) match
      case None => Right(None)
      case Some(ujson.Bool(value)) => Right(Some(value))
      case Some(_) => Left(invalid(s"'$path' must be a boolean"))

  private def optionalObject(obj: ujson.Obj, name: String, path: String): Result[Option[ujson.Value]] =
    obj.get(name).filterNot(_.isNull) match
      case None => Right(None)
      case Some(value @ ujson.Obj(_)) => Right(Some(value))
      case Some(_) => Left(invalid(s"'$path' must be an object"))

  def parse(body: Array[Byte], parser: RequestParser, caps: AgentHistory.Capabilities): Result[Reading] =
    for
      json   <- RequestParser.document(body)
      obj    <- json.objOpt.toRight(invalid("request body must be a JSON object"))
      _      <- AgentHistory.refused(obj)
      tools  <- readTools(obj).map(_.load(references(obj)))
      chat   <- chatFields(obj, tools, caps)
      parsed <- parser.parse(chat, chat = true)
    yield Reading(parsed, displayOf(obj), tools.deferred.values.toSeq)

  private def displayOf(obj: ujson.Obj): Option[String] =
    obj.get("thinking").flatMap(_.objOpt).flatMap(_.get("display")).flatMap(_.strOpt)

  /** The tools written at the front of the prompt, the tools the client has not loaded yet,
    * and the names of the tools a server would run.
    */
  private final case class Tools(front: Vector[ujson.Value] = Vector.empty, deferred: Map[String, ujson.Value] = Map.empty,
      servers: Set[String] = Set.empty):
    /** A loaded tool is placed behind the others, so the text before it stays as it was.
      * Qwen3.5 asks for a tool again and again and does not call it when its definition
      * appears only in the result that loaded it.
      */
    def load(names: Seq[String]): Tools = copy(front = front ++ names.flatMap(deferred.get), deferred = deferred -- names)

  /** The tools loaded by tool results in the history, in the order the results name them. */
  private def references(obj: ujson.Obj): Seq[String] =
    def blocks(value: Option[ujson.Value]) = value.flatMap(_.arrOpt).toSeq.flatten.flatMap(_.objOpt)
    (for
      message   <- blocks(obj.get("messages"))
      result    <- blocks(message.get("content"))
      reference <- blocks(result.get("content")) if reference.get("type").contains(ujson.Str("tool_reference"))
      name      <- reference.get("tool_name").flatMap(_.strOpt)
    yield name).distinct

  private def readTools(obj: ujson.Obj): Result[Tools] =
    obj.get("tools").filterNot(_.isNull).fold[Result[Seq[ujson.Value]]](Right(Nil))(_.arrOpt.map(_.toSeq).toRight(invalid("'tools' must be a list")))
      .flatMap { items =>
        items.zipWithIndex.foldLeft[Result[Tools]](Right(Tools())) { case (read, (item, index)) => read.flatMap(tool(_, item, index)) }
          .filterOrElse(tools => items.isEmpty || tools.front.nonEmpty || tools.deferred.nonEmpty,
            invalid("the request offers only tools a server would run, so no tool is left for the model"))
      }

  private def tool(before: Tools, item: ujson.Value, index: Int): Result[Tools] =
    item.objOpt.map(ujson.Obj(_)).toRight(invalid(s"tools[$index] must be an object")).flatMap { tool =>
      val path = s"tools[$index]"
      for
        name <- optionalString(tool, "name", s"$path.name")
        kind <- optionalString(tool, "type", s"$path.type")
        read <- kind match
          case Some(kind) if Seq("bash_", "text_editor_", "memory_").exists(kind.startsWith) =>
            Left(invalid(s"the typed client tool '${name.getOrElse(kind)}' is not supported in this version"))
          case Some(kind) if kind != "custom" => Right(before.copy(servers = before.servers ++ name))
          case _ =>
            for
              functionName <- name.toRight(invalid(s"$path needs a function name"))
              description <- optionalString(tool, "description", s"$path.description")
              schema <- optionalObject(tool, "input_schema", s"$path.input_schema")
              strict <- optionalBoolean(tool, "strict", s"$path.strict")
              defer <- optionalBoolean(tool, "defer_loading", s"$path.defer_loading")
            yield
              val fn = ujson.Obj("name" -> functionName)
              description.foreach(value => fn("description") = ujson.Str(value))
              schema.foreach(value => fn("parameters") = value)
              strict.foreach(value => fn("strict") = ujson.Bool(value))
              val chat = ujson.Obj("type" -> "function", "function" -> fn)
              if defer.contains(true) then before.copy(deferred = before.deferred.updated(functionName, chat))
              else before.copy(front = before.front :+ chat)
      yield read
    }

  private def chatFields(obj: ujson.Obj, tools: Tools, caps: AgentHistory.Capabilities): Result[ujson.Obj] =
    for
      messages <- obj.get("messages").filterNot(_.isNull) match
        case Some(ujson.Arr(items)) => Right(items.toSeq)
        case Some(_) => Left(invalid("'messages' must be a list"))
        case None => Left(invalid("'messages' is required"))
      converted <- messages.zipWithIndex.foldLeft[Result[Vector[ujson.Obj]]](Right(Vector.empty)) { case (acc, (item, index)) =>
        acc.flatMap(done => message(item, index, caps).map(done ++ _))
      }
      system <- systemMessage(obj.get("system"))
      merged = AgentHistory.mergeLeadingSystem(system.toSeq ++ AgentHistory.withoutOrphans(AgentHistory.resultsBehindCalls(converted)))
      _ <- Either.cond(merged.nonEmpty, (), invalid("'messages' is empty"))
      fields <- otherFields(obj, tools)
    yield
      val chat = ujson.Obj("messages" -> ujson.Arr.from(merged))
      obj.get("model").foreach(value => chat("model") = value)
      fields.foreach((name, value) => chat(name) = value)
      chat

  private def otherFields(obj: ujson.Obj, tools: Tools): Result[Map[String, ujson.Value]] =
    for
      thinking <- thinkingField(obj.get("thinking"))
      output   <- outputFields(obj.get("output_config"))
      choice   <- choiceField(obj, tools)
    yield
      val base = Vector(
        "temperature" -> obj.get("temperature"),
        "top_p" -> obj.get("top_p"),
        "top_k" -> obj.get("top_k"),
        "stream" -> obj.get("stream"),
        "max_tokens" -> obj.get("max_tokens"),
        "stop" -> obj.get("stop_sequences"),
      ).collect { case (name, Some(value)) if !value.isNull => name -> value }.toMap
      val think = if output.json then Some(false) else thinking
      base ++ Option.when(tools.front.nonEmpty)("tools" -> ujson.Arr.from(tools.front)) ++
          choice._1.map(value => "tool_choice" -> value) ++
          choice._2.map(value => "parallel_tool_calls" -> ujson.Bool(value)) ++
          think.map(value => "think" -> ujson.Bool(value)) ++
          output.fields

  private def thinkingField(value: Option[ujson.Value]): Result[Option[Boolean]] =
    value.filterNot(_.isNull) match
      case None => Right(None)
      case Some(ujson.Obj(fields)) =>
        fields.get("type").flatMap(_.strOpt) match
          case Some("disabled") => Right(Some(false))
          case Some("enabled" | "adaptive" | "between_tools") => Right(Some(true))
          case Some(other) => Left(invalid(s"'thinking.type' must be disabled, enabled, adaptive or between_tools (got '$other')"))
          case None => Left(invalid("'thinking.type' is required"))
      case Some(_) => Left(invalid("'thinking' must be an object"))

  private final case class Output(fields: Map[String, ujson.Value], json: Boolean)

  private def outputFields(value: Option[ujson.Value]): Result[Output] =
    value.filterNot(_.isNull) match
      case None => Right(Output(Map.empty, json = false))
      case Some(ujson.Obj(fields)) =>
        for
          effort <- fields.get("effort").filterNot(_.isNull) match
            case None => Right(None)
            case Some(ujson.Str(text)) => Right(Some(text match
              case "minimal" => "low"
              case "xhigh" | "max" => "max"
              case other => other))
            case Some(_) => Left(invalid("'output_config.effort' must be a string"))
          format <- fields.get("format") match
            case None | Some(ujson.Null) => Right(None)
            case Some(ujson.Obj(f)) => f.get("type").flatMap(_.strOpt) match
              case Some("json_schema") =>
                f.get("schema").toRight(invalid("output_config.format.schema is required")).map(schema =>
                  Some(ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "response", "schema" -> schema))))
              case Some("json_object") => Right(Some(ujson.Obj("type" -> "json_object")))
              case Some("text") => Right(Some(ujson.Obj("type" -> "text")))
              case Some(other) => Left(invalid(s"unsupported output_config.format.type '$other'"))
              case None => Left(invalid("output_config.format.type is required"))
            case Some(_) => Left(invalid("'output_config.format' must be an object"))
        yield
          val json = format.exists(_("type").str != "text")
          Output(Map.empty[String, ujson.Value] ++
            effort.map(value => "reasoning_effort" -> ujson.Str(value)) ++
            format.map(value => "response_format" -> value), json)
      case Some(_) => Left(invalid("'output_config' must be an object"))

  private def choiceField(obj: ujson.Obj, tools: Tools): Result[(Option[ujson.Value], Option[Boolean])] =
    obj.get("tool_choice").filterNot(_.isNull) match
      case None => Right((None, None))
      case Some(ujson.Obj(fields)) =>
        for
          typed <- fields.get("type").filterNot(_.isNull) match
            case None => Left(invalid("'tool_choice.type' is required"))
            case Some(ujson.Str(kind)) => Right(kind)
            case Some(_) => Left(invalid("'tool_choice.type' must be a string"))
          parallel <- fields.get("disable_parallel_tool_use").filterNot(_.isNull) match
            case None => Right(None)
            case Some(ujson.Bool(value)) => Right(Some(value))
            case Some(_) => Left(invalid("'tool_choice.disable_parallel_tool_use' must be a boolean"))
          chosen <- typed match
            case "auto" => Right((Some(ujson.Str("auto")), parallel.map(!_)))
            case "none" => Right((Some(ujson.Str("none")), parallel.map(!_)))
            // Parallel calls are the default of this protocol unless the client turns them off.
            case "any" => Right((Some(ujson.Str("required")), Some(!parallel.getOrElse(false))))
            case "tool" =>
              fields.get("name").flatMap(_.strOpt).toRight(invalid("'tool_choice.name' is required for type 'tool'")).flatMap { name =>
                if tools.servers.contains(name) then Left(invalid(s"tool_choice names '$name', a tool a server would run"))
                else Right((Some(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name))), parallel.map(!_)))
              }
            case other => Left(invalid(s"'tool_choice.type' must be auto, any, none or tool (got '$other')"))
        yield chosen
      case Some(_) => Left(invalid("'tool_choice' must be an object"))

  private def systemMessage(value: Option[ujson.Value]): Result[Option[ujson.Obj]] =
    value.filterNot(_.isNull) match
      case None => Right(None)
      case Some(_) =>
        systemText(value, "system").map(text => Option.when(text.nonEmpty)(ujson.Obj("role" -> "system", "content" -> text)))

  private def systemText(value: Option[ujson.Value], what: String): Result[String] =
    value.filterNot(_.isNull) match
      case None => Right("")
      case Some(ujson.Str(text)) => Right(stripAttribution(text))
      case Some(ujson.Arr(blocks)) =>
        val texts = blocks.toSeq.flatMap(block => block.objOpt.filter(_.get("type").flatMap(_.strOpt).contains("text")).flatMap(_.get("text")).flatMap(_.strOpt))
        Right(AgentHistory.text(texts.map(stripAttribution).filter(_.nonEmpty)))
      case Some(_) => Left(invalid(s"'$what' must be text or a list of text blocks"))

  private def stripAttribution(text: String): String =
    if text.startsWith("x-anthropic-billing-header:") then
      val at = text.indexOf('\n')
      if at < 0 then "" else text.substring(at + 1).stripPrefix("\n")
    else text

  private def message(item: ujson.Value, index: Int, caps: AgentHistory.Capabilities): Result[Seq[ujson.Obj]] =
    val path = s"messages[$index]"
    item.objOpt.toRight(invalid(s"$path must be an object")).flatMap { obj =>
      obj.get("role").flatMap(_.strOpt).toRight(invalid(s"$path.role must be a string")).flatMap {
        case role @ ("system" | "developer") => systemRole(obj, path, role)
        case "user" => userMessage(obj, path, caps)
        case "assistant" => assistantMessage(obj, path, caps)
        case other => Left(invalid(s"$path.role must be user, assistant or system (got '$other')"))
      }
    }

  private def systemRole(obj: ujson.Obj, path: String, role: String): Result[Seq[ujson.Obj]] =
    systemText(obj.get("content"), s"$path.content").map(content => Seq(ujson.Obj("role" -> role, "content" -> content)))

  private def userMessage(obj: ujson.Obj, path: String, caps: AgentHistory.Capabilities): Result[Seq[ujson.Obj]] =
    obj.get("content").filterNot(_.isNull) match
      case None => Right(Seq(ujson.Obj("role" -> "user")))
      case Some(ujson.Str(text)) => Right(Seq(ujson.Obj("role" -> "user", "content" -> text)))
      case Some(ujson.Arr(blocks)) =>
        blocks.toSeq.zipWithIndex.foldLeft[Result[(Vector[ujson.Obj], Vector[ContentPiece])]](Right((Vector.empty, Vector.empty))) {
          case (acc, (block, i)) => acc.flatMap { (tools, content) =>
            block.objOpt.flatMap(_.get("type")).flatMap(_.strOpt) match
              case Some("tool_result") =>
                toolResult(block, s"$path.content[$i]", caps).map(message => (tools :+ message, content))
              case Some("image") => imageBlock(block, s"$path.content[$i]", caps).map(piece => (tools, content :+ piece))
              case Some("document") => documentBlock(block, s"$path.content[$i]").map(piece => (tools, content :+ piece))
              case Some("text") =>
                Right((tools, content :+ ContentPiece.Text(block.objOpt.flatMap(_.get("text")).flatMap(_.strOpt).getOrElse(""))))
              case Some(_) => Right((tools, content))
              case None => Right((tools, content))
          }
        }.map { (tools, content) =>
          val parts = AgentHistory.mergeContent(content)
          val user = content match
            case Vector(ContentPiece.Text(text)) => Seq(ujson.Obj("role" -> "user", "content" -> text))
            case Vector() if tools.nonEmpty => Nil
            case _ => Seq(ujson.Obj("role" -> "user", "content" -> AgentHistory.contentValue(parts, ujson.Arr())))
          tools ++ user
        }
      case Some(_) => Left(invalid(s"$path.content must be text or a list of blocks"))

  private def assistantMessage(obj: ujson.Obj, path: String, caps: AgentHistory.Capabilities): Result[Seq[ujson.Obj]] =
    obj.get("content").filterNot(_.isNull) match
      case None => Right(Seq.empty)
      case Some(ujson.Str(text)) => Right(Seq(ujson.Obj("role" -> "assistant", "content" -> text)))
      case Some(ujson.Arr(blocks)) =>
        val parts = blocks.toSeq.zipWithIndex.foldLeft[Result[Vector[AgentHistory.AssistantPart]]](Right(Vector.empty)) {
          case (acc, (block, i)) => acc.flatMap { done =>
            block.objOpt.flatMap(_.get("type")).flatMap(_.strOpt) match
              case Some("thinking") => Right(done :+ AgentHistory.AssistantPart.Reasoning(thinkingText(block)))
              case Some("redacted_thinking") | Some("server_tool_use") => Right(done)
              case Some("text") => Right(done :+ AgentHistory.AssistantPart.Text(block.objOpt.flatMap(_.get("text")).flatMap(_.strOpt).getOrElse("")))
              case Some("tool_use") =>
                val named = for
                  name <- block.objOpt.flatMap(_.get("name")).flatMap(_.strOpt)
                  id = block.objOpt.flatMap(_.get("id")).flatMap(_.strOpt)
                  args = AgentHistory.arguments(block.objOpt.flatMap(_.get("input")))
                yield AgentHistory.AssistantPart.Call(id, name, args)
                named.toRight(invalid(s"$path.content[$i].name is required")).map(part => done :+ part)
              case Some(kind) if kind.endsWith("_tool_result") => Right(done)
              case _ => Right(done)
          }
        }
        parts.map(AgentHistory.assistant(_, caps))
      case Some(_) => Left(invalid(s"$path.content must be text or a list of blocks"))

  private def thinkingText(block: ujson.Value): String =
    val text = block.objOpt.flatMap(_.get("thinking")).flatMap(_.strOpt).getOrElse("")
    if text.nonEmpty then text
    else block.objOpt.flatMap(_.get("signature")).flatMap(_.strOpt).flatMap { signature =>
      Try(new String(Base64.getDecoder.decode(signature), UTF_8)).toOption.filter(text => text.nonEmpty && !text.contains('\uFFFD'))
    }.getOrElse("")

  private def imageBlock(block: ujson.Value, path: String, caps: AgentHistory.Capabilities): Result[ContentPiece] =
    block.objOpt.flatMap(_.get("source")).flatMap(_.objOpt).toRight(invalid(s"$path.source is required")).flatMap { source =>
      source.get("type").flatMap(_.strOpt) match
        case Some("base64") =>
          source.get("data").flatMap(_.strOpt).toRight(invalid(s"$path.source.data is required")).map { data =>
            if caps.images then ContentPiece.Part(AgentHistory.imagePart(data)) else ContentPiece.Text(AgentHistory.ImagePlaceholder)
          }
        case Some("url" | "file") => Left(invalid("image URLs and file ids are not supported"))
        case _ => Left(invalid(s"$path.source.type must be base64"))
    }

  private def documentBlock(block: ujson.Value, path: String): Result[ContentPiece] =
    block.objOpt.flatMap(_.get("source")).flatMap(_.objOpt).toRight(invalid(s"$path.source is required")).flatMap { source =>
      source.get("type").flatMap(_.strOpt) match
        case Some("text") => Right(ContentPiece.Text(source.get("data").flatMap(_.strOpt).getOrElse("")))
        case Some("url" | "file") => Left(invalid("document URLs and file ids are not supported"))
        case _ => Right(ContentPiece.Text(AgentHistory.DocumentPlaceholder))
    }

  private def toolResult(block: ujson.Value, path: String, caps: AgentHistory.Capabilities): Result[ujson.Obj] =
    val obj = block.objOpt.toRight(invalid(s"$path must be an object"))
    obj.flatMap { fields =>
      fields.get("tool_use_id").flatMap(_.strOpt).toRight(invalid(s"$path.tool_use_id is required")).flatMap { id =>
        val isError = fields.get("is_error").flatMap(_.boolOpt).contains(true)
        toolResultContent(fields.get("content"), path, caps, isError).map(AgentHistory.toolMessage(id, _))
      }
    }

  private def toolResultContent(value: Option[ujson.Value], path: String, caps: AgentHistory.Capabilities, isError: Boolean): Result[ujson.Value] =
    val prefix = if isError then "Error: " else ""
    value.filterNot(_.isNull) match
      case None => Right(ujson.Str(prefix))
      case Some(ujson.Str(text)) => Right(ujson.Str(prefix + text))
      case Some(ujson.Arr(blocks)) =>
        blocks.toSeq.zipWithIndex.foldLeft[Result[Vector[ContentPiece]]](Right(Vector.empty)) {
          case (acc, (block, i)) => acc.flatMap { done =>
            block.objOpt.flatMap(_.get("type")).flatMap(_.strOpt) match
              case Some("text") =>
                Right(done :+ ContentPiece.Text(block.objOpt.flatMap(_.get("text")).flatMap(_.strOpt).getOrElse("")))
              case Some("tool_reference") =>
                block.objOpt.flatMap(_.get("tool_name")).flatMap(_.strOpt)
                  .fold(Right(done))(name => Right(done :+ ContentPiece.Text(s"$name is loaded and can be called now.")))
              case Some("image") => imageBlock(block, s"$path.content[$i]", caps).map(done :+ _)
              case Some("document") => documentBlock(block, s"$path.content[$i]").map(done :+ _)
              case _ => Right(done)
          }
        }.map { pieces =>
          val merged = AgentHistory.mergeContent(pieces)
          if merged.exists { case _: ContentPiece.Part => true; case _ => false } then
            val parts = merged.flatMap {
              case ContentPiece.Text(text) => Seq(AgentHistory.textPart(text))
              case ContentPiece.Part(part) => Seq(part)
            }
            if isError then ujson.Arr.from(AgentHistory.textPart("Error: ") +: parts) else ujson.Arr.from(parts)
          else ujson.Str(prefix + merged.collect { case ContentPiece.Text(text) => text }.mkString)
        }
      case Some(other) => Right(ujson.Str(prefix + HistoryJson.compact(other)))
