package scallama.server

import scallama.{Prompt, StrictToolFormat, sequence}
import scallama.sampling.{CoderToolGrammar, GemmaToolGrammar, JsonGrammar, Lfm2MoeToolGrammar, MuseToolGrammar}
import scallama.tokenizer.{DeclaredTypes, ToolChoice}
import scala.collection.immutable.VectorMap

/** Selects the grammar before the HTTP server starts writing a response. When the prompt
  * already contains the call opening, a forced JSON tool can use only its argument grammar.
  */
private final case class StructuredOutput(prompt: Prompt, grammar: Option[JsonGrammar] = None, tool: Option[String] = None,
                                          autoTools: Map[String, JsonGrammar] = Map.empty, coderTools: Map[String, CoderToolGrammar] = Map.empty,
                                          gemmaTools: Map[String, GemmaToolGrammar] = Map.empty,
                                          lfmTools: Map[String, Lfm2MoeToolGrammar] = Map.empty, parallelToolCalls: Boolean = false,
                                          oneCall: Boolean = false)

private object StructuredOutput:
  import JsonFields.{Result, refuse}

  private def field(value: ujson.Value, key: String): Option[ujson.Value] = value.objOpt.flatMap(_.get(key))
  private def compile(schema: ujson.Value): Result[JsonGrammar] =
    JsonGrammar.compile(schema).left.map(HttpError.invalid)

  def read(prompt: Prompt, format: Option[ujson.Value], native: StrictToolFormat, parallel: Option[Boolean], holdNames: Boolean = false,
           bindThinkingCall: Prompt.Chat => Boolean = _.thinking): Result[StructuredOutput] =
    for
      response <- format match
        case None        => Right(None)
        case Some(value) => formatGrammar(value)
      output <- prompt match
        case chat: Prompt.Chat if chat.tools.nonEmpty && chat.choice != ToolChoice.Never =>
          for
            _      <- response.flatMap(_ => answerBesideTools(chat, native)).toLeft(())
            output <- ToolPlan(chat, native, parallel, holdNames = holdNames,
              bindThinkingCall = bindThinkingCall(chat), answers = response.nonEmpty).resolve
          yield output.copy(grammar = output.grammar.orElse(response))
        // An answer held to a schema starts at its first token.
        // At that point no opening can lead the model past its tools, so the prompt leaves
        // the tools out.
        case chat: Prompt.Chat if response.nonEmpty => Right(StructuredOutput(chat.copy(tools = Nil, choice = ToolChoice.Auto), response))
        case _ => Right(StructuredOutput(prompt, response))
    yield output

  private def formatGrammar(value: ujson.Value): Result[Option[JsonGrammar]] =
    field(value, "type").flatMap(_.strOpt) match
      case Some("text")        => Right(None)
      case Some("json_object") => Right(Some(JsonGrammar.anyObject))
      case Some("json_schema") =>
        for
          spec   <- field(value, "json_schema").toRight(HttpError.invalid("response_format.json_schema is required"))
          _      <- Either.cond(field(spec, "strict").forall(_.boolOpt.isDefined), (), HttpError.invalid("json_schema.strict must be a boolean"))
          schema <- field(spec, "schema").toRight(HttpError.invalid("response_format.json_schema.schema is required"))
          parsed <- compile(schema)
        yield Some(parsed)
      case _ => refuse("unsupported response_format.type")

  /** Why an answer held to a schema cannot be used with these tools, if it cannot. */
  private def answerBesideTools(chat: Prompt.Chat, native: StrictToolFormat): Option[HttpError] = native match
    case _ if chat.choice != ToolChoice.Auto =>
      Some(HttpError.invalid("an output schema together with tools needs tool_choice \"auto\": a demanded call leaves no answer to hold to the schema"))
    case StrictToolFormat.LlamaJson =>
      Some(HttpError.invalid("Llama 3 writes a tool call as plain JSON, which cannot be told from an answer held to a schema: send response_format or tools, not both"))
    case StrictToolFormat.Unsupported | StrictToolFormat.Inkling =>
      Some(HttpError.invalid("this model's template cannot combine an output schema with tools; Qwen3, Qwen3.5, Qwen3-Coder, Granite 4, Gemma 4, Muse Glimmer 1.5, Mistral 3 and NemoChonk can"))
    case StrictToolFormat.QwenJson | StrictToolFormat.Mistral | StrictToolFormat.MistralCall | StrictToolFormat.CoderXml | StrictToolFormat.GraniteXml |
        StrictToolFormat.Gemma | StrictToolFormat.Muse | StrictToolFormat.Lfm2Moe => None

  private final case class NamedFunction(name: String, definition: ujson.Value)

  /** @param answers whether an answer together with the calls is held to a schema, which binds every call as well */
  private final class ToolPlan(chat: Prompt.Chat, native: StrictToolFormat, parallel: Option[Boolean],
                               holdNames: Boolean, bindThinkingCall: Boolean, answers: Boolean):
    private val functions = chat.tools.map(t => field(t, "function").getOrElse(t))
    private def onlyFunctions = chat.tools.forall(t => field(t, "type").forall(_ == ujson.Str("function")))
    private def strict(f: ujson.Value) = field(f, "strict").exists(_.boolOpt.contains(true))
    private def functionName(f: ujson.Value) = field(f, "name").flatMap(_.strOpt)
    private val forced = chat.choice match
      case ToolChoice.Function(name) => functions.filter(f => functionName(f).contains(name))
      case ToolChoice.Required if functions.size == 1 => functions
      case _ => Nil
    private val auto = chat.choice == ToolChoice.Auto
    private val anyStrict = functions.exists(strict)
    private val required = chat.choice == ToolChoice.Required
    private val limitOne = parallel.contains(false)

    // A named choice must finish after that function's call when the number of calls or
    // strict tools matters, and also where `bindThinkingCall` asks for it and the template can
    // hold the one name. Only that function's parameters matter, even if another function is
    // strict.
    private val bindForced = forced.nonEmpty && (anyStrict || (!required && parallel.isDefined) ||
      (bindThinkingCall && holdNames && native.allowsParallel && forced.size == 1 && forced.headOption.flatMap(functionName).exists(native.validName)))
    private val selectRequired = required && native.allowsParallel && parallel.isDefined && (functions.sizeIs > 1 || parallel.contains(true))

    // With several ordinary functions and `required`, the grammar holds the call envelope
    // and limits the name to the offered functions. The arguments stay the model's. This
    // needs a template whose grammar can pick one of several names and spell every name, and
    // an answer that nothing else has to end (`holdNames`: no stop strings, speech or video
    // in parts). Elsewhere the model writes the name itself.
    private val holdName = required && holdNames && !anyStrict && forced.isEmpty && native.allowsParallel &&
      onlyFunctions &&
      functions.forall(f => functionName(f).exists(native.validName)) && functions.flatMap(functionName).distinct.size == functions.size
    private val selectName = auto || selectRequired || holdName

    // When one function must be called, that function is named: the call header fixes the name.
    private def plain: Prompt.Chat =
      forced.headOption.filter(_ => required).flatMap(functionName).fold(chat)(name => chat.copy(choice = ToolChoice.Function(name)))

    private def namedChoice: Boolean = chat.choice match
      case ToolChoice.Function(_) => true
      case _                      => false

    def resolve: Result[StructuredOutput] =
      if functions.exists(f => field(f, "strict").exists(_.boolOpt.isEmpty)) then refuse("function.strict must be a boolean")
      else if native.keepsFirstCall && !anyStrict && !answers then
        // Naming one function asks for that call alone; the model continues to other calls.
        Right(StructuredOutput(plain, oneCall = limitOne || namedChoice))
      else if forced.sizeIs > 1 && bindForced then refuse("a constrained named tool requires a unique function name")
      else if required && limitOne && functions.sizeIs > 1 && !native.allowsParallel then
        refuse("this template cannot select one required tool from several with parallel_tool_calls=false")
      else if auto && anyStrict && parallel.contains(true) && !native.allowsParallel then
        refuse("this template does not support parallel strict tool calls")
      else if (selectName && (anyStrict || holdName || answers)) || bindForced || limitOne then constrained
      else if forced.isEmpty && anyStrict then refuse(
        if parallel.isEmpty then "tool_choice \"required\" with several strict functions needs parallel_tool_calls in the request (true to allow several calls, false for one), or a named tool_choice"
        else "this template cannot constrain a required call among several strict functions with parallel_tool_calls=true; name one function in tool_choice")
      else Right(StructuredOutput(plain))

    private def constrained: Result[StructuredOutput] =
      val candidates = if selectName then functions else forced
      for
        _ <- Either.cond(candidates.nonEmpty, (), HttpError.invalid("tool_choice names a function that the tools do not offer"))
        // A notation whose reader keeps only the first call reaches this point with strict
        // tools, or with an answer held to a schema.
        _ <- Either.cond(native.constrains, (), HttpError.invalid(
          if limitOne && !native.keepsFirstCall then "this template cannot enforce parallel_tool_calls=false"
          else "structured outputs in tool calls are not supported by this model's template: send its tools without 'strict'"))
        _ <- Either.cond(!selectName || onlyFunctions, (), HttpError.invalid("constrained tool choices must be functions"))
        named <- candidates.map { fn =>
          val name = functionName(fn)
          name.filter(native.validName).toRight(HttpError.invalid(native.nameProblem(name.getOrElse("")))).map(NamedFunction(_, fn))
        }.sequence
        _ <- Either.cond(named.map(_.name).distinct.size == named.size, (), HttpError.invalid("constrained tool choices require unique function names"))
        prompt = if selectName then chat
          else named.headOption.fold(chat)(fn => chat.copy(choice = ToolChoice.Function(fn.name)))
        output <- grammars(prompt, named)
      yield output.copy(parallelToolCalls = selectName && parallel.contains(true))

    private def grammars(prompt: Prompt.Chat, named: Seq[NamedFunction]): Result[StructuredOutput] =
      native match
        case StrictToolFormat.CoderXml | StrictToolFormat.GraniteXml =>
          bind(named)(CoderToolGrammar.compile, CoderToolGrammar.loose).map(tools => StructuredOutput(prompt, coderTools = tools))
        case StrictToolFormat.Muse =>
          bind(named)(MuseToolGrammar.compile, _ => MuseToolGrammar.loose).map(tools => StructuredOutput(prompt, coderTools = tools))
        case StrictToolFormat.Gemma =>
          bind(named)(GemmaToolGrammar.compile, GemmaToolGrammar.loose).map(tools => StructuredOutput(prompt, gemmaTools = tools))
        case StrictToolFormat.Lfm2Moe =>
          bind(named)(Lfm2MoeToolGrammar.compile, Lfm2MoeToolGrammar.loose).map(tools => StructuredOutput(prompt, lfmTools = tools))
        case StrictToolFormat.QwenJson | StrictToolFormat.LlamaJson | StrictToolFormat.Mistral | StrictToolFormat.MistralCall =>
          bind(named)(JsonGrammar.compile, _ => JsonGrammar.anyObject).flatMap { tools =>
            if selectName then Right(StructuredOutput(prompt, autoTools = tools))
            else tools.headOption match
              case Some((name, grammar)) => Right(StructuredOutput(prompt, grammar = Some(grammar), tool = Some(name)))
              case None                  => refuse("constrained tool choice requires a compiled grammar")
          }
        case StrictToolFormat.Unsupported | StrictToolFormat.Inkling => refuse("constrained tools require a supported native argument format")

  private def bind[A](functions: Seq[NamedFunction])(compile: ujson.Value => Either[String, A], loose: ujson.Value => A): Result[Map[String, A]] =
    functions.map { case NamedFunction(name, fn) =>
      val parameters = field(fn, "parameters")
      val grammar = if field(fn, "strict").contains(ujson.True) then
        objectSchema(name, parameters).flatMap(schema => compile(schema).left.map(e => HttpError.invalid(s"tool '$name': $e")))
      else Right(loose(parameters.getOrElse(ujson.Obj())))
      grammar.map(name -> _)
    }.sequence.map(VectorMap.from)

  private def objectSchema(name: String, parameters: Option[ujson.Value]): Result[ujson.Value] =
    parameters.filter(v => field(DeclaredTypes.dereferenced(v), "type").contains(ujson.Str("object")))
      .toRight(HttpError.invalid(s"strict tool '$name' requires an object schema"))
