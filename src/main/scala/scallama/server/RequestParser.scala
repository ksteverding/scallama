package scallama.server

import scallama.{CompletionRequest, Prompt, Rejection, StrictToolFormat, sequence, traverse}
import scallama.sampling.{JsonGrammar, SamplingParams, SamplingRange}
import scallama.tokenizer.{BoundedJson, ChatTemplate, HistoryJson, Media, Message, ReasoningEffort, Role, ToolCall, ToolChoice}
import scala.annotation.unroll

/** Why a request is refused, as an HTTP error. */
final case class Refusal(status: Int, code: String, message: String):
  def json(native: Boolean = false): ujson.Obj =
    val kind = if status >= 500 || code == "tool_call_missing" then "server_error" else "invalid_request_error"
    if native then ujson.Obj("error" -> message, "code" -> code)
    else ujson.Obj("error" -> ujson.Obj("message" -> message, "type" -> kind, "code" -> code))

object Refusal:
  def invalid(message: String): Refusal = prepared(Refusal(400, "invalid_request", message))

  /** Media readers also serve standalone callers and carry their failures as text.
    * Keep contention on the HTTP exchange so every protocol can report the same refusal.
    */
  private def prepared(error: Refusal): Refusal =
    if scallama.Preparation.current.exists(_.busy) then Refusal(503, Rejection.Busy.code, Rejection.Busy.message) else error

  /** What an exception that got this far is to a client: a failed `require` is the request's
    * fault and says so; any other is the server's own, and says no more than its message.
    */
  def failure(error: Throwable): Refusal =
    if scallama.Messages.isRequire(error) then invalid(scallama.Messages.text(error))
    else Refusal(500, "internal_error", scallama.Messages.text(error))

  /** What the engine's own reasons look like to a client. */
  def of(rejection: Rejection): Refusal =
    val status = rejection match
      case Rejection.Closed | Rejection.Busy | Rejection.QueueTimeout | Rejection.OutOfMemory(_) | Rejection.DeviceFailed(_) | Rejection.NoCapacity(_) => 503
      case Rejection.RequestTimeout => 504
      case Rejection.Budget(_) | Rejection.ResponseSize => 413
      case _ => 400
    prepared(Refusal(status, rejection.code, rejection.message))

/** A completion request as a client sent it.
  *
  * @param includeUsage whether a stream ends with the token counts
  */
/** @param aloud whether the answer is to be spoken as well
  * @param parts whether a video in the request is to be looked at part by part
  */
final case class Parsed(request: CompletionRequest, stream: Boolean, includeUsage: Boolean, aloud: Boolean = false, parts: Boolean = false)

/** Reads the JSON of the OpenAI completion protocols. Reading yields a request or the reason
  * why there is none; nothing is thrown.
  *
  * @param supportsTools  whether the model's family has a format for tool calls
  * @param supportsImages whether the model takes images
  * @param supportsAudio  and sound
  * @param unknown        what the model comes with for images and sound that the engine does not know
  * @param noVideo        why a model that takes images takes no video, if it does not
  * @param thinksUnasked  whether the model reasons where a request for a written answer leaves `think` out
  */
final class RequestParser(modelName: String, supportsTools: Boolean, supportsImages: Boolean, supportsAudio: Boolean,
                          jsonTools: Boolean = false, coderTools: Boolean = false, @unroll toolFormat: StrictToolFormat = StrictToolFormat.Unsupported,
                          @unroll unknown: scallama.UnknownParts = scallama.UnknownParts.Nothing, @unroll checkModel: Boolean = false,
                          @unroll noVideo: Option[String] = None, @unroll reasonsBeforeCall: Prompt.Chat => Boolean = _.thinking,
                          @unroll thinksUnasked: Boolean = false):
  import RequestParser.*
  import Refusal.invalid

  // Older callers report only the notation. JSON alone cannot promise parallel calls.
  private val nativeFormat =
    if toolFormat != StrictToolFormat.Unsupported then toolFormat
    else if coderTools then StrictToolFormat.CoderXml
    else if jsonTools then StrictToolFormat.LlamaJson
    else StrictToolFormat.Unsupported

  /** @param chat whether the request is a chat completion (messages) or a plain one (a prompt) */
  def parse(body: Array[Byte], chat: Boolean): Result[Parsed] =
    for
      json   <- document(body)
      obj    <- json.objOpt.toRight(invalid("request body must be a JSON object"))
      _ <- Either.cond(!checkModel || obj.get("model").forall(_.strOpt.exists(_.stripSuffix(":latest") == modelName.stripSuffix(":latest"))),
        (), Refusal(404, "model_not_found", s"completions are served by '$modelName'"))
      parsed <- request(chat)(using Fields(obj.toMap))
    yield parsed

  private def request(chat: Boolean)(using Fields): Result[Parsed] =
    for
      _        <- watcherControls
      prompt   <- if chat then conversation else field("prompt")(text).flatMap(_.toRight(invalid("'prompt' is required"))).map(Prompt.Raw(_))
      sampling <- sampling
      limit    <- field("max_completion_tokens")(number)
      older    <- field("max_tokens")(number)
      _        <- tokenLimit("max_completion_tokens", limit)
      _        <- tokenLimit("max_tokens", older)
      stop     <- field("stop") { case ujson.Str(one) => Seq(one); case ujson.Arr(many) if many.forall(_.strOpt.isDefined) => many.map(_.str).toSeq }
      stream   <- field("stream")(flag)
      options  <- field("stream_options") { case ujson.Obj(o) => o.get("include_usage").exists(_.boolOpt.contains(true)) }
      salt     <- field("cache_salt")(text)
      // An answer that is spoken as well is asked for as OpenAI's API asks for it.
      spoken   <- field("modalities") { case ujson.Arr(kinds) if kinds.forall(_.strOpt.isDefined) => kinds.exists(_.str == "audio") }
      parts    <- field("video_parts")(flag)
      format   <- field("response_format") { case value => value }
      parallel <- field("parallel_tool_calls")(flag)
      logProbs <- logProbsRequested(chat)
      output   <- StructuredOutput.read(prompt, format, nativeFormat, parallel,
                 bindThinkingCall = chat => logProbs.isEmpty && reasonsBeforeCall(chat),
                 holdNames = stop.forall(_.isEmpty) && !spoken.contains(true) && !parts.contains(true))
      request = CompletionRequest(output.prompt, sampling, limit.orElse(older).fold(Int.MaxValue)(_.toInt), stop.getOrElse(Nil),
        grammar = output.grammar, strictTool = output.tool, autoTools = output.autoTools, coderTools = output.coderTools,
        gemmaTools = output.gemmaTools, parallelToolCalls = output.parallelToolCalls, cacheSalt = salt.getOrElse(""), logProbs = logProbs).nativeEnvelope(nativeFormat, reasonsBeforeCall)
      _        <- Either.cond((request.grammar.isEmpty && !request.constrainedNativeTools) || (!spoken.contains(true) && !parts.contains(true) && stop.forall(_.isEmpty)),
                    (), invalid("structured generation requires text output without custom stop strings"))
      _        <- Either.cond(request.logProbs.isEmpty || (request.grammar.isEmpty && !request.constrainedNativeTools && request.strictTool.isEmpty && !spoken.contains(true) && !parts.contains(true)),
                    (), invalid("log probabilities are not available with structured generation, tools, or a spoken/video-part answer"))
    yield Parsed(
      request,
      stream.getOrElse(false),
      options.getOrElse(false),
      aloud = spoken.getOrElse(false),
      parts = parts.getOrElse(false),
    )

  private def watcherControls(using fields: Fields): Result[Unit] =
    if !fields.values.get("video_parts").contains(ujson.True) then Right(())
    else
      val allowed = Set("model", "messages", "video_parts")
      val silent = Map("stream" -> ujson.False, "tools" -> ujson.Arr(), "tool_choice" -> ujson.Str("none"),
        "modalities" -> ujson.Arr("text"), "n" -> ujson.Num(1), "logprobs" -> ujson.False)
      fields.values.collectFirst { case (name, value) if !allowed(name) && !silent.get(name).contains(value) =>
        invalid(s"'video_parts' does not support '$name'")
      }.toLeft(())

  private def logProbsRequested(chat: Boolean)(using Fields): Result[Option[Int]] =
    if chat then
      for
        lpFlag <- field("logprobs")(flag)
        top    <- field("top_logprobs")(number)
        _      <- Either.cond(top.isEmpty || lpFlag.contains(true), (), invalid("'top_logprobs' requires 'logprobs: true'"))
        _      <- Either.cond(top.forall(n => n.isValidInt && n.toInt >= 0 && n.toInt <= 20), (), invalid("'top_logprobs' must be an integer between 0 and 20"))
      yield lpFlag.filter(identity).map(_ => top.fold(0)(_.toInt))
    else
      field("logprobs") { case v => v }.flatMap {
        case None | Some(ujson.Null) | Some(ujson.Bool(false)) => Right(None)
        case Some(ujson.Num(n)) if n == 0 => Right(None)
        case Some(_) => Left(invalid("'logprobs' is not supported on /v1/completions; use /v1/chat/completions"))
      }

  /** A token limit is a whole positive number a 32-bit integer holds; the refusal names the
    * field, as the sampler's ranges do.
    */
  private def tokenLimit(name: String, value: Option[Double]): Result[Unit] =
    Either.cond(value.forall(n => n.isValidInt && n.toInt > 0), (), invalid(s"'$name' must be a whole number from 1 to 2147483647"))

  /** The highest temperature the server takes, as OpenAI's API does. */
  private val MaxTemperature = 2

  private def sampling(using Fields): Result[SamplingParams] =
    val defaults = SamplingParams()
    for
      temperature <- field("temperature")(number)
      topK        <- field("top_k")(number)
      topP        <- field("top_p")(number)
      seed        <- field("seed")(number)
      // The values are checked as they came, before a double is narrowed to the float or the
      // integer the sampler keeps: a fraction of top_k, a top_p just above one, and a value
      // that rounds to zero or beyond a float are refused rather than changed.
      _           <- SamplingRange.of(
                       temperature.getOrElse(defaults.temperature.toDouble),
                       topK.getOrElse(defaults.topK.toDouble),
                       topP.getOrElse(defaults.topP.toDouble),
                     ).fold[Result[Unit]](Right(())) { range =>
                       Left(invalid(s"'${range.field}' must be ${range.requirement}"))
                     }
      // OpenAI's range: beyond 2 the answer is noise that rarely reaches a stop token and runs
      // to the end of the context. The command line keeps any temperature.
      _           <- Either.cond(temperature.forall(_ <= MaxTemperature), (), invalid(s"'temperature' must be from 0 to $MaxTemperature"))
      // A seed with a fraction, or beyond a 64-bit integer, would become another seed.
      _           <- Either.cond(seed.forall(s => s.isWhole && s >= Long.MinValue.toDouble && s < Long.MaxValue.toDouble), (), invalid("'seed' must be a whole number that a 64-bit integer holds"))
    yield SamplingParams(
      temperature.fold(defaults.temperature)(_.toFloat),
      topK.fold(defaults.topK)(_.toInt),
      topP.fold(defaults.topP)(_.toFloat),
      seed.map(_.toLong),
    )

  private def conversation(using Fields): Result[Prompt.Chat] =
    for
      listed   <- field("messages")(list).flatMap(_.toRight(invalid("'messages' is required")))
      _        <- validateMessages(listed, summon[Fields].values.get("video_parts").contains(ujson.True))
      ordered  <- ToolHistory.inCallOrder(listed)
      messages <- ordered.traverse(message)
      _        <- Either.cond(messages.nonEmpty, (), invalid("'messages' is empty"))
      offered  <- field("tools")(list).map(_.getOrElse(Nil))
      _        <- toolSchemas(offered)
      wanted   <- field("tool_choice") { case choice => choice }
      chosen   <- toolChoice(wanted, offered)
      (tools, choice) = chosen
      usesTools = tools.nonEmpty || messages.exists(m => m.role == Role.Tool || m.toolCalls.nonEmpty)
      _        <- Either.cond(supportsTools || !usesTools, (), Refusal(400, "tools_not_supported", s"tool calling is not supported for $modelName"))
      thinking <- field("think")(flag)
      stated   <- field("reasoning_effort")(text)
      effort   <- stated.fold[Result[Option[ReasoningEffort]]](Right(Option.unless(thinking.contains(false))(ReasoningEffort.Medium)))(
        value => ReasoningEffort.parse(value).left.map(invalid).map(Some(_)))
      // A spoken answer begins without a reasoning block (`Engine.completeAloud`).
      spoken   =  summon[Fields].values.get("modalities").exists(_.arrOpt.exists(_.exists(_.strOpt.contains("audio"))))
    yield Prompt.Chat(messages, thinking.getOrElse((thinksUnasked && !spoken) || (choice != ToolChoice.Auto && stated.nonEmpty)), tools, choice, effort)

  private def validateMessages(messages: Seq[ujson.Value], watching: Boolean): Result[Unit] =
    def check(msg: ujson.Value, index: Int): Result[Unit] =
      val path = s"messages[$index]"
      val obj = msg.objOpt.fold(Map.empty[String, ujson.Value])(_.toMap)
      val tool = obj.get("role").contains(ujson.Str("tool"))
      def parts(key: String): Result[Seq[MessagePart]] =
        val items = obj.get(key).flatMap(_.arrOpt).toSeq.flatten
        if tool && key == "content" && !items.exists(MessagePart.identifiesList) then Right(Nil)
        else items.zipWithIndex.traverse { (item, i) =>
          MessagePart.read(item).flatMap {
            case MessagePart.File("input_audio", _, _) if !supportsAudio => Left(invalid(unknown.noSound.getOrElse(s"$modelName cannot be given sound")))
            case MessagePart.File(kind, _, _) if kind != "input_audio" && !supportsImages => Left(invalid(unknown.noImages.getOrElse(s"$modelName cannot be given images or video")))
            case video @ MessagePart.File("input_video" | "video_url", _, _) => noVideo.map(invalid).toLeft(video)
            case part => Right(part)
          }.left.map(e => e.copy(message = s"$path.$key[$i]: ${e.message}"))
        }
      val functions = obj.get("tool_calls").flatMap(_.arrOpt).toSeq.flatten.zipWithIndex
      for
        body <- parts("content")
        _ <- parts("reasoning_content")
        _ <- Either.cond(!watching || (messages.size == 1 && obj.get("role").contains(ujson.Str("user")) &&
          obj.keySet.subsetOf(Set("role", "content")) && MessagePart.videoQuestion(body)), (), invalid("'video_parts' requires one user message with one video and a question"))
        _ <- functions.traverse { (call, i) =>
          val at = s"$path.tool_calls[$i].function.arguments"
          def objectOnly(value: ujson.Value): Result[ujson.Value] =
            Either.cond(value.objOpt.isDefined, value, invalid(s"$at must be a JSON object"))
          call.objOpt.flatMap(_.get("function")).flatMap(_.objOpt) match
            case None => Right(())
            case Some(fields) => fields.get("arguments") match
              case None => Right(())
              case Some(ujson.Str(args)) =>
                (if args.isBlank then Right(ujson.Obj()) else document(args, at))
                  .flatMap(objectOnly).map(value => fields("arguments") = value)
              case Some(ujson.Null) => Right(fields("arguments") = ujson.Obj())
              case Some(value) => objectOnly(value).map(_ => ())
        }
      yield ()
    messages.zipWithIndex.iterator.map(check).collectFirst { case Left(error) => error }.toLeft(())

  /** Check each declaration before the template or the repeat guard reads it. */
  private def toolSchemas(offered: Seq[ujson.Value]): Result[Unit] =
    offered.iterator.zipWithIndex.flatMap { (tool, index) =>
      ChatTemplate.functionObject(tool) match
        case None =>
          val label = tool.objOpt.flatMap(_.get("name")).flatMap(_.strOpt).fold(s"tools[$index]")(name => s"tool '$name'")
          Some(s"$label must be a function object or wrap one in 'function'")
        case Some(fn) => fn.obj.get("name").flatMap(_.strOpt) match
          case None => Some(s"tools[$index] needs a function name")
          case Some(name) => fn.obj.get("parameters").flatMap(schemaProblem(_)).map(problem => s"tool '$name': $problem")
    }.nextOption().map(invalid).toLeft(())

  /** The tools the model may use and whether it has to: `tool_choice` is "auto", "none",
    * "required" or names one of the offered functions.
    */
  private def toolChoice(wanted: Option[ujson.Value], offered: Seq[ujson.Value]): Result[(Seq[ujson.Value], ToolChoice)] =
    wanted match
      case None | Some(ujson.Str("auto"))                  => Right((offered, ToolChoice.Auto))
      case Some(ujson.Str("none"))                         => Right((Nil, ToolChoice.Auto))
      case Some(ujson.Str("required")) if offered.nonEmpty => Right((offered, ToolChoice.Required))
      case Some(other) =>
        // Echoing a value nested beyond the schema bound would exhaust the stack as it is written.
        val shown = other.render()
        functionName(other).filter(name => offered.exists(functionName(_).contains(name))).map(name => (offered, ToolChoice.Function(name)))
          .toRight(invalid(s"tool_choice $shown must be \"auto\", \"none\", \"required\" or one of the functions in 'tools'"))

  private def message(json: ujson.Value): Result[Message] =
    json.objOpt.toRight(invalid("a message must be an object")).flatMap(obj => message(using Fields(obj.toMap)))

  private def message(using fields: Fields): Result[Message] =
    def present(name: String) = fields.values.get(name).filterNot(_.isNull)
    for
      role      <- field("role")(text).map(_.flatMap(Role.parse)).flatMap(_.toRight(invalid("message role must be system, developer, user, assistant or tool")))
      calls     <- field("tool_calls")(list).map(_.getOrElse(Nil)).flatMap(_.map(toolCall).sequence)
      body      <- present("content").map(c => if role == Role.Tool then toolContent(c) else content(c)).getOrElse(Either.cond(calls.nonEmpty, Content("", Nil), invalid("message content is required")))
      reasoning <- present("reasoning_content").fold[Result[Option[String]]](Right(None))(content(_).map(c => Some(c.text)))
      commentary <- field("commentary")(text)
      images = body.media.collect { case image @ (_: Media.Image | _: Media.Video) => image }
      sounds = body.media.collect { case sound: Media.Audio => sound }
      _         <- Either.cond(supportsImages || images.isEmpty, (), invalid(unknown.noImages.getOrElse(s"$modelName cannot be given images or video")))
      _         <- Either.cond(supportsAudio || sounds.isEmpty, (), invalid(unknown.noSound.getOrElse(s"$modelName cannot be given sound")))
    yield Message(role, body.text, calls, reasoning, body.media, commentary)

  private def toolCall(json: ujson.Value): Result[ToolCall] =
    val named = for
      function <- json.objOpt.flatMap(_.get("function")).flatMap(_.objOpt)
      name     <- function.get("name").flatMap(_.strOpt)
    yield (name, function.get("arguments"))
    named.toRight(invalid("tool_calls must be function calls with a name and JSON arguments")).map { (name, args) =>
      ToolCall(name, args.getOrElse(ujson.Obj()))
    }

  /** The result of a tool is text, a list of parts, or JSON of any other shape: that is passed
    * on as its JSON text, as the arguments of a call are.
    */
  private def toolContent(json: ujson.Value): Result[Content] =
    def asJson = Right(Content(Message.plain(HistoryJson.compact(json)), Nil))
    json match
      case _: ujson.Obj => asJson
      case ujson.Arr(items) if !items.exists(MessagePart.identifiesList) => asJson
      case _ => content(json)

  /** Message content is a string or a list of parts: text, images and sound. */
  private def content(json: ujson.Value): Result[Content] = json match
    case ujson.Str(text)  => Right(Content(Message.plain(text), Nil))
    case ujson.Arr(parts) => parts.toSeq.traverse(part).map(all => Content(all.map(_.text).mkString, all.flatMap(_.media)))
    case _                => Left(invalid("message content must be text or a list of parts"))

  /** One part of a message: its text, or a mark in the text and the image or sound that goes there. */
  private def part(json: ujson.Value): Result[Content] =
    MessagePart.read(json).flatMap(_.decode)

private[scallama] object RequestParser:
  type Result[A] = Either[Refusal, A]

  /** The fields of the JSON object being read. */
  final case class Fields(values: Map[String, ujson.Value])

  /** Text with, for each image or sound, a mark where it goes. */
  final case class Content(text: String, media: Seq[Media])

  /** The field `name` read by `read`, if it is there and not null; a refusal if it is there
    * and `read` does not apply to it.
    */
  def field[A](name: String)(read: PartialFunction[ujson.Value, A])(using fields: Fields): Result[Option[A]] =
    fields.values.get(name).filterNot(_.isNull) match
      case None        => Right(None)
      case Some(value) => read.lift(value).map(Some(_)).toRight(Refusal.invalid(s"'$name' has the wrong type"))

  val number: PartialFunction[ujson.Value, Double]        = { case ujson.Num(n) => n }
  val text: PartialFunction[ujson.Value, String]          = { case ujson.Str(s) => s }
  val flag: PartialFunction[ujson.Value, Boolean]         = { case ujson.Bool(b) => b }
  val list: PartialFunction[ujson.Value, Seq[ujson.Value]] = { case ujson.Arr(items) => items.toSeq }

  /** Child schemas can be single values, lists, or maps keyed by caller-chosen names.
    * Annotations and literal values such as defaults do not contain schema keywords.
    */
  private def schemaProblem(value: ujson.Value, path: String = "parameters", depth: Int = 1): Option[String] =
    if depth > JsonGrammar.maxDepth then Some(s"$path exceeds the maximum schema depth of ${JsonGrammar.maxDepth}")
    else value.objOpt.iterator.flatMap(_.iterator).flatMap {
      case ("required", names) if !isRequiredList(names) => Some(s"$path.required must be an array of strings")
      case ("properties", props) if props.objOpt.isEmpty => Some(s"$path.properties must be an object")
      case (key @ ("properties" | "patternProperties" | "dependentSchemas" | "dependencies" | "definitions" | "$defs"), ujson.Obj(children)) =>
        children.iterator.flatMap((name, child) => schemaProblem(child, s"$path.$key.$name", depth + 1))
      case (key @ ("items" | "prefixItems" | "allOf" | "anyOf" | "oneOf"), ujson.Arr(children)) =>
        children.iterator.zipWithIndex.flatMap((child, i) => schemaProblem(child, s"$path.$key[$i]", depth + 1))
      case (key @ ("items" | "additionalItems" | "contains" | "additionalProperties" | "propertyNames" | "not" |
            "if" | "then" | "else" | "unevaluatedItems" | "unevaluatedProperties" | "contentSchema"), child) =>
        schemaProblem(child, s"$path.$key", depth + 1)
      case _ => None
    }.nextOption()

  def document(body: ujson.Readable, root: String = "$"): Result[ujson.Value] =
    BoundedJson.read(body, scallama.Preparation.depth).left.map {
      case BoundedJson.Problem.TooDeep(path, limit) => Refusal.invalid(s"$root${path.drop(1)} exceeds the maximum JSON depth of $limit")
      case BoundedJson.Problem.Invalid if root == "$" => Refusal(400, "invalid_json", "request body is not valid JSON")
      case BoundedJson.Problem.Invalid => Refusal.invalid(s"$root must contain JSON arguments")
    }

  private def isRequiredList(value: ujson.Value): Boolean =
    value.arrOpt.exists(_.forall(_.strOpt.isDefined))

  /** The name of a tool, given as a function object or as an object that has a `function`. */
  def functionName(tool: ujson.Value): Option[String] =
    ChatTemplate.functionObject(tool).flatMap(_.obj.get("name")).flatMap(_.strOpt)
