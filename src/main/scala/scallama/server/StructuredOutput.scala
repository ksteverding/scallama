package scallama.server

import scallama.{Prompt, StrictToolFormat, sequence}
import scallama.sampling.{CoderToolGrammar, GemmaToolGrammar, JsonGrammar}
import scallama.tokenizer.ToolChoice
import scala.collection.immutable.VectorMap

/** Selects the grammar before the HTTP server starts writing a response. A forced JSON tool
  * can use its argument grammar alone when the prompt already contains the call opening.
  */
private final case class StructuredOutput(prompt: Prompt, grammar: Option[JsonGrammar] = None, tool: Option[String] = None,
                                          autoTools: Map[String, JsonGrammar] = Map.empty, coderTools: Map[String, CoderToolGrammar] = Map.empty,
                                          gemmaTools: Map[String, GemmaToolGrammar] = Map.empty, parallelToolCalls: Boolean = false)

private object StructuredOutput:
  type Result[A] = Either[Refusal, A]
  private def field(value: ujson.Value, key: String): Option[ujson.Value] = value.objOpt.flatMap(_.get(key))
  private def compile(schema: ujson.Value): Result[JsonGrammar] =
    JsonGrammar.compile(schema).left.map(Refusal.invalid)

  def read(prompt: Prompt, format: Option[ujson.Value], native: StrictToolFormat, parallel: Option[Boolean], holdNames: Boolean = false,
           bindThinkingCall: Prompt.Chat => Boolean = _.thinking): Result[StructuredOutput] =
    for
      response <- format match
        case None => Right(None)
        case Some(value) => field(value, "type").flatMap(_.strOpt) match
          case Some("text")        => Right(None)
          case Some("json_object") => Right(Some(JsonGrammar.anyObject))
          case Some("json_schema") =>
            for
              spec   <- field(value, "json_schema").toRight(Refusal.invalid("response_format.json_schema is required"))
              _      <- Either.cond(field(spec, "strict").forall(_.boolOpt.isDefined), (), Refusal.invalid("json_schema.strict must be a boolean"))
              schema <- field(spec, "schema").toRight(Refusal.invalid("response_format.json_schema.schema is required"))
              parsed <- compile(schema)
            yield Some(parsed)
          case _ => Left(Refusal.invalid("unsupported response_format.type"))
      output <- prompt match
        case chat: Prompt.Chat if chat.tools.nonEmpty && response.nonEmpty =>
          Left(Refusal.invalid("combining an output schema with tools is unsupported"))
        case chat: Prompt.Chat if chat.tools.nonEmpty => toolOutput(chat, native, parallel, holdNames, bindThinkingCall(chat))
        case _ => Right(StructuredOutput(prompt, response))
    yield output

  private def toolOutput(chat: Prompt.Chat, native: StrictToolFormat, parallel: Option[Boolean], holdNames: Boolean, bindThinkingCall: Boolean): Result[StructuredOutput] =
    val functions = chat.tools.map(t => field(t, "function").getOrElse(t))
    def strict(f: ujson.Value) = field(f, "strict").exists(_.boolOpt.contains(true))
    def functionName(f: ujson.Value) = field(f, "name").flatMap(_.strOpt)
    val forced = chat.choice match
      case ToolChoice.Function(name) => functions.filter(f => functionName(f).contains(name))
      case ToolChoice.Required if functions.size == 1 => functions
      case _ => Nil
    val auto = chat.choice == ToolChoice.Auto
    val anyStrict = functions.exists(strict)
    val required = chat.choice == ToolChoice.Required
    val limitOne = parallel.contains(false)
    // A named choice must finish after that function when call counts or strict tools
    // are in play. Only its parameters are relevant, even if a sibling is strict.
    val bindForced = forced.nonEmpty && (anyStrict || (!required && parallel.isDefined) ||
      (bindThinkingCall && holdNames && native.allowsParallel && forced.size == 1 && forced.headOption.flatMap(functionName).exists(native.validName)))
    val selectRequired = required && native.allowsParallel && parallel.isDefined && (functions.sizeIs > 1 || parallel.contains(true))
    // Several ordinary functions and `required`: the grammar holds the envelope and the name to
    // those offered, the arguments stay the model's. Only where the template's grammar can pick one
    // of several, where every name can be spelled in it, and where nothing else has to end the
    // answer (stop strings, speech); elsewhere the model writes the name, as before.
    val holdName = required && holdNames && !anyStrict && forced.isEmpty && native.allowsParallel &&
      chat.tools.forall(t => field(t, "type").forall(_ == ujson.Str("function"))) &&
      functions.forall(f => functionName(f).exists(native.validName)) && functions.flatMap(functionName).distinct.size == functions.size
    val selectName = auto || selectRequired || holdName
    if functions.exists(f => field(f, "strict").exists(_.boolOpt.isEmpty)) then Left(Refusal.invalid("function.strict must be a boolean"))
    else if forced.sizeIs > 1 && bindForced then Left(Refusal.invalid("a constrained named tool requires a unique function name"))
    else if required && limitOne && functions.sizeIs > 1 && !native.allowsParallel then
      Left(Refusal.invalid("this template cannot select one required tool from several with parallel_tool_calls=false"))
    else if auto && anyStrict && parallel.contains(true) && !native.allowsParallel then
      Left(Refusal.invalid("this template does not support parallel strict tool calls"))
    else if (selectName && (anyStrict || holdName)) || bindForced || limitOne then
      val candidates = if selectName then functions else forced
      for
        _ <- Either.cond(candidates.nonEmpty, (), Refusal.invalid("tool_choice names a function that the tools do not offer"))
        _ <- Either.cond(native != StrictToolFormat.Unsupported, (), Refusal.invalid(
          if limitOne then "this template cannot enforce parallel_tool_calls=false" else "strict tools require a supported native argument format"))
        _ <- Either.cond(!selectName || chat.tools.forall(t => field(t, "type").forall(_ == ujson.Str("function"))), (), Refusal.invalid("constrained tool choices must be functions"))
        named <- candidates.map { fn =>
          functionName(fn).filter(native.validName).toRight(Refusal.invalid(native.nameProblem(functionName(fn).getOrElse("")))).map(_ -> fn)
        }.sequence
        _ <- Either.cond(named.map(_._1).distinct.size == named.size, (), Refusal.invalid("constrained tool choices require unique function names"))
        prompt = if selectName then chat
          else named match
            case (name, _) :: _ => chat.copy(choice = ToolChoice.Function(name))
            case Nil            => chat
        output <- native match
          case StrictToolFormat.CoderXml | StrictToolFormat.GraniteXml =>
            bind(named)(CoderToolGrammar.compile, CoderToolGrammar.loose).map(tools => StructuredOutput(prompt, coderTools = tools))
          case StrictToolFormat.Gemma =>
            bind(named)(GemmaToolGrammar.compile, GemmaToolGrammar.loose).map(tools => StructuredOutput(prompt, gemmaTools = tools))
          case StrictToolFormat.QwenJson | StrictToolFormat.LlamaJson =>
            bind(named)(JsonGrammar.compile, _ => JsonGrammar.anyObject).flatMap { tools =>
              if selectName then Right(StructuredOutput(prompt, autoTools = tools))
              else tools.headOption match
                case Some((name, grammar)) => Right(StructuredOutput(prompt, grammar = Some(grammar), tool = Some(name)))
                case None                  => Left(Refusal.invalid("constrained tool choice requires a compiled grammar"))
            }
          case StrictToolFormat.Unsupported => Left(Refusal.invalid("constrained tools require a supported native argument format"))
      yield output.copy(parallelToolCalls = selectName && parallel.contains(true))
    else if forced.isEmpty && anyStrict then Left(Refusal.invalid(
      if parallel.isEmpty then "tool_choice \"required\" with several strict functions needs parallel_tool_calls in the request (true to allow several calls, false for one), or a named tool_choice"
      else "this template cannot constrain a required call among several strict functions with parallel_tool_calls=true; name one function in tool_choice"))
    // One function that has to be called is that function named: its header fixes the name.
    else Right(StructuredOutput(forced.headOption.filter(_ => required).flatMap(functionName).fold(chat)(name => chat.copy(choice = ToolChoice.Function(name)))))

  private def bind[A](functions: Seq[(String, ujson.Value)])(compile: ujson.Value => Either[String, A], loose: ujson.Value => A): Result[Map[String, A]] =
    functions.map { (name, fn) =>
      val parameters = field(fn, "parameters")
      val grammar = if field(fn, "strict").contains(ujson.True) then
        objectSchema(name, parameters).flatMap(schema => compile(schema).left.map(e => Refusal.invalid(s"tool '$name': $e")))
      else Right(loose(parameters.getOrElse(ujson.Obj())))
      grammar.map(name -> _)
    }.sequence.map(VectorMap.from)

  private def objectSchema(name: String, parameters: Option[ujson.Value]): Result[ujson.Value] =
    parameters.filter(v => field(v, "type").contains(ujson.Str("object"))).toRight(Refusal.invalid(s"strict tool '$name' requires an object schema"))
