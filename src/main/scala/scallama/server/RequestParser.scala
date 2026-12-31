package scallama.server

import scallama.{CompletionRequest, Preparation, Prompt, StrictToolFormat, UnknownParts, sequence, traverse}
import scallama.sampling.{JsonGrammar, SamplingParams, SamplingRange}
import scallama.tokenizer.{BoundedJson, ChatTemplate, HistoryJson, Media, Message, ReasoningEffort, Role, ToolCall, ToolChoice}
import scala.annotation.unroll
import JsonFields.Result

/** A completion request as a client sent it.
  *
  * @param includeUsage whether a stream ends with the token counts
  * @param aloud        whether the answer is spoken as well
  * @param parts        whether a video in the request is looked at part by part
  */
final case class Parsed(request: CompletionRequest, stream: Boolean, includeUsage: Boolean, aloud: Boolean = false, parts: Boolean = false)

/** Reads the JSON of the OpenAI completion protocols. Reading returns a request or the reason
  * why there is none. It never throws.
  *
  * @param supportsTools  whether the model's family has a format for tool calls
  * @param supportsImages whether the model takes images
  * @param supportsAudio  whether the model takes sound
  * @param unknown        the parts the model comes with for images and sound that the engine does not know
  * @param noVideo        why a model that takes images takes no video, if it does not take video
  * @param thinksUnasked  whether the model reasons when a request for a written answer leaves `think` out
  */
final class RequestParser(modelName: String, supportsTools: Boolean, supportsImages: Boolean, supportsAudio: Boolean,
                          @unroll toolFormat: StrictToolFormat = StrictToolFormat.Unsupported,
                          @unroll unknown: UnknownParts = UnknownParts.Nothing, @unroll checkModel: Boolean = false,
                          @unroll noVideo: Option[String] = None, @unroll reasonsBeforeCall: Prompt.Chat => Boolean = _.thinking,
                          @unroll thinksUnasked: Boolean = false, @unroll defaultEffort: Option[ReasoningEffort] = Some(ReasoningEffort.Medium),
                          @unroll reasonsBeforeJson: Boolean = false):
  import RequestParser.*
  import HttpError.invalid

  /** @param chat whether the request is a chat completion (messages) or a plain one (a prompt) */
  def parse(body: Array[Byte], chat: Boolean): Result[Parsed] =
    document(body).flatMap(parse(_, chat))

  /** The same from a JSON value already read. */
  def parse(json: ujson.Value, chat: Boolean): Result[Parsed] =
    def matchesModel(value: ujson.Value) =
      value.strOpt.exists(_.stripSuffix(":latest") == modelName.stripSuffix(":latest"))
    for
      obj    <- json.objOpt.toRight(invalid("request body must be a JSON object"))
      _ <- Either.cond(!checkModel || obj.get("model").filterNot(_.isNull).forall(matchesModel),
        (), HttpError(404, "model_not_found", s"completions are served by '$modelName'"))
      parsed <- request(chat)(using Fields(obj.toMap))
    yield parsed

  private def request(chat: Boolean)(using fields: Fields): Result[Parsed] =
    for
      _        <- watcherControls
      _        <- unhonoured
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
      // A request asks for a spoken answer the same way OpenAI's API does.
      spoken   <- field("modalities") { case ujson.Arr(kinds) if kinds.forall(_.strOpt.isDefined) => kinds.exists(_.str == "audio") }
      parts    <- field("video_parts")(flag)
      format   = fields.get("response_format")
      parallel <- field("parallel_tool_calls")(flag)
      logProbs <- logProbsRequested(chat)
      lens     <- LensOption.parse
      textOnly = !spoken.contains(true) && !parts.contains(true)
      output   <- StructuredOutput.read(prompt, format, toolFormat, parallel,
                 bindThinkingCall = history => logProbs.isEmpty && reasonsBeforeCall(history),
                 holdNames = stop.forall(_.isEmpty) && textOnly)
      request = CompletionRequest(output.prompt, sampling, limit.orElse(older).fold(Int.MaxValue)(_.toInt), stop.getOrElse(Nil),
        grammar = output.grammar, strictTool = output.tool, autoTools = output.autoTools, coderTools = output.coderTools,
        gemmaTools = output.gemmaTools, lfmTools = output.lfmTools, parallelToolCalls = output.parallelToolCalls, cacheSalt = salt.getOrElse(""), logProbs = logProbs,
        oneCall = output.oneCall, lens = lens).nativeEnvelope(toolFormat, reasonsBeforeCall, reasonsBeforeJson)
      unconstrained = request.grammar.isEmpty && !request.constrainedNativeTools
      _        <- Either.cond(unconstrained || (textOnly && stop.forall(_.isEmpty)),
                    (), invalid("structured generation requires text output without custom stop strings"))
      _        <- Either.cond(request.logProbs.isEmpty || (unconstrained && request.strictTool.isEmpty && textOnly),
                    (), invalid("log probabilities are not available with structured generation, tools, or a spoken/video-part answer"))
      _        <- Either.cond(lens.isEmpty || textOnly, (), invalid("'lens' is not supported with spoken or video-part answers"))
    yield Parsed(
      request,
      stream = stream.getOrElse(false),
      includeUsage = options.getOrElse(false),
      aloud = spoken.getOrElse(false),
      parts = parts.getOrElse(false),
    )

  private def watcherControls(using fields: Fields): Result[Unit] =
    if !fields.videoParts then Right(())
    else
      val allowed = Set("model", "messages", "video_parts")
      val silent = Map("stream" -> ujson.False, "tools" -> ujson.Arr(), "tool_choice" -> ujson.Str("none"),
        "modalities" -> ujson.Arr("text"), "n" -> ujson.Num(1), "logprobs" -> ujson.False)
      fields.values.collectFirst { case (name, value) if !allowed(name) && !silent.get(name).contains(value) =>
        invalid(s"'video_parts' does not support '$name'")
      }.toLeft(())

  /** Fields of the protocol that the engine does not honour are refused when they would change
    * the answer. Many clients send all these fields with values that change nothing, and those
    * requests pass.
    */
  private def unhonoured(using fields: Fields): Result[Unit] =
    def zero(value: ujson.Value) = value.numOpt.contains(0.0)
    val harmless: Map[String, ujson.Value => Boolean] = Map(
      "n" -> (_.numOpt.contains(1.0)),
      "suffix" -> (_.strOpt.contains("")),
      "presence_penalty" -> zero,
      "frequency_penalty" -> zero,
      "logit_bias" -> (bias => bias.objOpt.exists(_.values.forall(zero)) || bias.arrOpt.exists(_.isEmpty)))
    fields.values.collectFirst { case (name, value) if !value.isNull && harmless.get(name).exists(rule => !rule(value)) =>
      val why = if name == "n" then "one choice is returned, so 'n' must be 1" else s"'$name' has no effect here: leave it out"
      HttpError(400, "unsupported", why)
    }.toLeft(())

  private def logProbsRequested(chat: Boolean)(using fields: Fields): Result[Option[Int]] =
    if chat then
      for
        lpFlag <- field("logprobs")(flag)
        top    <- field("top_logprobs")(number)
        _      <- Either.cond(top.isEmpty || lpFlag.contains(true), (), invalid("'top_logprobs' requires 'logprobs: true'"))
        _      <- Either.cond(top.forall(n => n.isValidInt && n.toInt >= 0 && n.toInt <= MaxTopLogProbs), (),
                    invalid(s"'top_logprobs' must be an integer between 0 and $MaxTopLogProbs"))
      yield lpFlag.collect { case true => top.fold(0)(_.toInt) }
    else
      fields.get("logprobs") match
        case None | Some(ujson.Bool(false)) => Right(None)
        case Some(ujson.Num(n)) if n == 0 => Right(None)
        case Some(_) => Left(invalid("'logprobs' is not supported on /v1/completions; use /v1/chat/completions"))

  /** A token limit must be a positive whole number that fits in a 32-bit integer. The refusal
    * names the field, as the sampler's range errors do.
    */
  private def tokenLimit(name: String, value: Option[Double]): Result[Unit] =
    Either.cond(value.forall(n => n.isValidInt && n.toInt > 0), (), invalid(s"'$name' must be a whole number from 1 to ${Int.MaxValue}"))

  /** The highest temperature the server accepts, as OpenAI's API does. */
  private val MaxTemperature = 2

  private def sampling(using Fields): Result[SamplingParams] =
    val defaults = SamplingParams()
    for
      temperature <- field("temperature")(number)
      topK        <- field("top_k")(number)
      topP        <- field("top_p")(number)
      minP        <- field("min_p")(number)
      seed        <- field("seed") { case n: ujson.Num => HistoryJson.exactLong(n) }
      // The values are checked as they arrived, before a double is narrowed to the float or the
      // integer the sampler keeps. A top_k with a fraction, a top_p or min_p just above one, and a
      // value that rounds to zero or beyond what a float can hold are refused rather than changed.
      _           <- SamplingRange.of(
                       temperature.getOrElse(defaults.temperature.toDouble),
                       topK.getOrElse(defaults.topK.toDouble),
                       topP.getOrElse(defaults.topP.toDouble),
                       minP.getOrElse(defaults.minP.toDouble),
                     ).map(range => invalid(s"'${range.field}' must be ${range.requirement}")).toLeft(())
      // This is OpenAI's range: beyond 2 the answer is noise that rarely reaches a stop token and
      // runs to the end of the context. The command line accepts any temperature.
      _           <- Either.cond(temperature.forall(_ <= MaxTemperature), (), invalid(s"'temperature' must be from 0 to $MaxTemperature"))
      // A seed with a fraction, or outside the range of a 64-bit integer, would become another seed.
      _           <- Either.cond(seed.forall(_.isDefined), (), invalid("'seed' must be a whole number that a 64-bit integer holds"))
    yield SamplingParams(
      temperature = temperature.fold(defaults.temperature)(_.toFloat),
      topK = topK.fold(defaults.topK)(_.toInt),
      topP = topP.fold(defaults.topP)(_.toFloat),
      seed = seed.flatten,
      minP = minP.fold(defaults.minP)(_.toFloat),
    )

  private def conversation(using fields: Fields): Result[Prompt.Chat] =
    for
      listed   <- field("messages")(list).flatMap(_.toRight(invalid("'messages' is required")))
      _        <- validateMessages(listed, fields.videoParts)
      ordered  <- ToolHistory.inCallOrder(listed)
      messages <- ordered.traverse(message)
      _        <- Either.cond(messages.nonEmpty, (), invalid("'messages' is empty"))
      offered  <- field("tools")(list).map(_.getOrElse(Nil))
      _        <- toolSchemas(offered)
      chosen   <- toolChoice(fields.get("tool_choice"), offered)
      usesTools = chosen.tools.nonEmpty || messages.exists(m => m.role == Role.Tool || m.toolCalls.nonEmpty)
      _        <- Either.cond(supportsTools || !usesTools, (), HttpError(400, "tools_not_supported", s"tool calling is not supported for $modelName"))
      reasoning <- reasoning
    yield Prompt.Chat(messages, reasoning.on, chosen.tools, chosen.choice, reasoning.effort)

  /** Whether the answer is to begin with reasoning, and how much. `think` decides first, then
    * the switch other servers use for templates (`chat_template_kwargs.enable_thinking`, or
    * `enable_thinking` next to it), then the effort (`reasoning_effort`, or `reasoning.effort` as
    * in Responses). An effort of `none` means no reasoning. The model's own habit decides last.
    */
  private def reasoning(using fields: Fields): Result[Reasoning] =
    for
      think    <- field("think")(flag)
      template <- field("chat_template_kwargs") { case ujson.Obj(o) => o.toMap }
      enabled  <- field("enable_thinking")(flag)(using Fields(template.getOrElse(Map.empty)))
      direct   <- field("enable_thinking")(flag)
      named    <- field("reasoning_effort")(text)
      nested   <- field("reasoning") { case ujson.Obj(o) => o.toMap }
      inside   <- field("effort")(text)(using Fields(nested.getOrElse(Map.empty)))
      stated   =  named.orElse(inside)
      asked    =  think.orElse(enabled).orElse(direct)
      none     =  stated.contains("none")
      // A model that always reasons treats `none` as its lowest effort.
      effort   <- stated match
        case None | Some("none") => Right(None)
        case Some(level)         => ReasoningEffort.parse(level).left.map(invalid).map(Some(_))
      // Check an explicit effort here, before an omitted effort gets the Scala API's default.
      _ <- Either.cond(toolFormat != StrictToolFormat.Mistral || defaultEffort != Some(ReasoningEffort.High) || !effort.contains(ReasoningEffort.Medium), (),
        invalid("NemoChonk's reasoning effort must be low, high or max (got 'medium')"))
      // A spoken answer begins without a reasoning block (`Engine.completeAloud`).
      spoken   = fields.audio
    yield
      val on = asked.getOrElse(!spoken && !none && (thinksUnasked || stated.nonEmpty))
      def fallback =
        if none && !asked.contains(true) then Some(ReasoningEffort.Low)
        else if asked.contains(false) then None
        else defaultEffort
      Reasoning(on, effort.orElse(fallback))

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
            case file: MessagePart.File if file.kind == MessagePart.Kind.Audio && !supportsAudio =>
              Left(invalid(unknown.noSound.getOrElse(s"$modelName cannot be given sound")))
            case file: MessagePart.File if file.kind != MessagePart.Kind.Audio && !supportsImages =>
              Left(invalid(unknown.noImages.getOrElse(s"$modelName cannot be given images or video")))
            case _: MessagePart.File if key == "reasoning_content" => Left(invalid("reasoning_content takes text only"))
            case file: MessagePart.File if file.kind.video => noVideo.map(invalid).toLeft(file)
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
              case Some(_: EncodedArguments) => Right(())
              case Some(ujson.Str(args)) =>
                val read = if args.isBlank then Right(ujson.Obj()) else BoundedJson.read(args, Preparation.depth) match
                  // A call the model sent with broken JSON arguments went out as written, and the client sends it back.
                  case Left(BoundedJson.Problem.Invalid) => Right(AgentHistory.arguments(Some(ujson.Str(args))))
                  case Left(BoundedJson.Problem.TooDeep(path, limit)) => Left(tooDeep(at, path, limit))
                  case Right(value) => objectOnly(value)
                read.map { value =>
                  fields("arguments") = if toolFormat.mistral && args.nonEmpty then EncodedArguments(args, value) else value
                }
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
        case Some(_) if tool.obj.get("type").flatMap(_.strOpt).contains("namespace") =>
          Some(s"tools[$index] is a namespace, which only the Responses API takes: offer its functions one by one")
        case Some(fn) => fn.obj.get("name").flatMap(_.strOpt) match
          case None => Some(s"tools[$index] needs a function name")
          case Some(name) => fn.obj.get("parameters").flatMap(schemaProblem(_)).map(problem => s"tool '$name': $problem")
    }.nextOption().map(invalid).toLeft(())

  /** The tools the model may use, and whether it has to use them. `tool_choice` is "auto",
    * "none", "required" or names one of the offered functions.
    */
  private def toolChoice(wanted: Option[ujson.Value], offered: Seq[ujson.Value]): Result[ToolOffer] =
    wanted match
      case None | Some(ujson.Str("auto"))                  => Right(ToolOffer(offered, ToolChoice.Auto))
      case Some(ujson.Str("none"))                         =>
        Right(if offered.nonEmpty && supportsTools then ToolOffer(offered, ToolChoice.Never) else ToolOffer(Nil, ToolChoice.Auto))
      case Some(ujson.Str("required")) if offered.nonEmpty => Right(ToolOffer(offered, ToolChoice.Required))
      case Some(other) =>
        // Echoing a value nested deeper than the schema allows would overflow the stack when rendered.
        val shown = other.render()
        functionName(other).filter(name => offered.exists(functionName(_).contains(name))).map(name => ToolOffer(offered, ToolChoice.Function(name)))
          .toRight(invalid(s"tool_choice $shown must be \"auto\", \"none\", \"required\" or one of the functions in 'tools'"))

  private def message(json: ujson.Value): Result[Message] =
    json.objOpt.toRight(invalid("a message must be an object")).flatMap(obj => message(using Fields(obj.toMap)))

  private def message(using fields: Fields): Result[Message] =
    for
      role      <- field("role")(text).map(_.flatMap(Role.parse)).flatMap(_.toRight(invalid("message role must be system, developer, user, assistant or tool")))
      calls     <- field("tool_calls")(list).map(_.getOrElse(Nil)).flatMap(_.map(toolCall).sequence)
      body      <- fields.get("content") match
        case Some(value) if role == Role.Tool => toolContent(value)
        case Some(value) => content(value)
        case None => Either.cond(calls.nonEmpty || role == Role.Assistant, Content("", Nil), invalid("message content is required"))
      // Some clients send back what a model thought as `reasoning`.
      reasoning <- fields.get("reasoning_content").orElse(fields.get("reasoning").filter(_.strOpt.isDefined)) match
        case None        => Right(None)
        case Some(value) => content(value).map(c => Some(c.text))
      commentary <- field("commentary")(text)
      images = body.media.collect { case image @ (_: Media.Image | _: Media.Video) => image }
      sounds = body.media.collect { case sound: Media.Audio => sound }
      _         <- Either.cond(supportsImages || images.isEmpty, (), invalid(unknown.noImages.getOrElse(s"$modelName cannot be given images or video")))
      _         <- Either.cond(supportsAudio || sounds.isEmpty, (), invalid(unknown.noSound.getOrElse(s"$modelName cannot be given sound")))
      id = if toolFormat.mistral then fields.get("tool_call_id").flatMap(_.strOpt) else None
    yield Message(role, body.text, calls, reasoning, body.media, commentary, id)

  private def toolCall(json: ujson.Value): Result[ToolCall] =
    val named = for
      function <- json.objOpt.flatMap(_.get("function")).flatMap(_.objOpt)
      name     <- function.get("name").flatMap(_.strOpt)
    yield (name, function.get("arguments"))
    named.toRight(invalid("tool_calls must be function calls with a name and JSON arguments")).map { (name, args) =>
      val id = if toolFormat.mistral then json.obj.get("id").flatMap(_.strOpt) else None
      args match
        case Some(encoded: EncodedArguments) =>
          ToolCall(name, encoded.decoded, id, rawArguments = Option.when(toolFormat.mistral)(encoded.str))
        case _ => ToolCall(name, args.getOrElse(ujson.Obj()), id)
    }

  /** The result of a tool is text, a list of parts, or JSON of any other shape. JSON of any other
    * shape is passed on as its JSON text, as the arguments of a call are.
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

  /** One part of a message: its text, or a mark in the text with the image or sound that goes there. */
  private def part(json: ujson.Value): Result[Content] =
    MessagePart.read(json).flatMap(_.decode)

private[scallama] object RequestParser:

  // The chat-completions limit counts alternatives in addition to the sampled token.
  private inline val MaxTopLogProbs = 20

  /** A checked argument string in a history. Mistral replays the exact spelling the client sent,
    * while the repeat guard and the other templates need the JSON object the string spells out.
    */
  private[server] final class EncodedArguments(text: String, val decoded: ujson.Value) extends ujson.Str(text)

  /** The fields of the JSON object being read. */
  final case class Fields(values: Map[String, ujson.Value]):
    def get(name: String): Option[ujson.Value] = values.get(name).filterNot(_.isNull)
    def videoParts: Boolean = values.get("video_parts").contains(ujson.True)
    def audio: Boolean = values.get("modalities").exists(_.arrOpt.exists(_.exists(_.strOpt.contains("audio"))))

  private final case class ToolOffer(tools: Seq[ujson.Value], choice: ToolChoice)

  /** Whether the model is to reason, and with what effort when its format states one. */
  final case class Reasoning(on: Boolean, effort: Option[ReasoningEffort])

  /** Text with a mark where each image or sound goes. */
  final case class Content(text: String, media: Seq[Media])

  /** Reads the field `name` with `read` when it is there and not null. Returns a refusal when it
    * is there and `read` does not apply to it.
    */
  private def field[A](name: String)(read: PartialFunction[ujson.Value, A])(using fields: Fields): Result[Option[A]] =
    fields.get(name) match
      case None        => Right(None)
      case Some(value) => read.lift(value).map(Some(_)).toRight(HttpError.invalid(s"'$name' has the wrong type"))

  private val number: PartialFunction[ujson.Value, Double]        = { case ujson.Num(n) => n }
  private val text: PartialFunction[ujson.Value, String]          = { case ujson.Str(s) => s }
  private val flag: PartialFunction[ujson.Value, Boolean]         = { case ujson.Bool(b) => b }
  private val list: PartialFunction[ujson.Value, Seq[ujson.Value]] = { case ujson.Arr(items) => items.toSeq }

  /** Child schemas can be single values, lists, or maps keyed by names the caller chooses.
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

  /** The JSON of `body`, which a refusal calls by its `name`. */
  def document(body: ujson.Readable, name: String = "request body"): Result[ujson.Value] =
    BoundedJson.read(body, Preparation.depth, keepFieldDecimals = true).left.map {
      case BoundedJson.Problem.TooDeep(path, limit) => tooDeep("$", path, limit)
      case BoundedJson.Problem.Invalid => HttpError(400, "invalid_json", s"$name is not valid JSON, or has a number of more than ${BoundedJson.LongestNumber} characters")
    }

  private[server] def tooDeep(root: String, path: String, limit: Int): HttpError =
    HttpError.invalid(s"$root${path.drop(1)} exceeds the maximum JSON depth of $limit")

  private def isRequiredList(value: ujson.Value): Boolean =
    value.arrOpt.exists(_.forall(_.strOpt.isDefined))

  /** The name of a tool, given as a function object or as an object that has a `function`. */
  private def functionName(tool: ujson.Value): Option[String] =
    ChatTemplate.functionObject(tool).flatMap(_.obj.get("name")).flatMap(_.strOpt)
