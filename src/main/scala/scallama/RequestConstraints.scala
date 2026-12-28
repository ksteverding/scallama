package scallama

import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, JsonGrammar}
import scallama.tokenizer.{ChatTemplate, ToolChoice}

/** Chooses what constrains a request's answer to its schema and its tool calls, or says why
  * this model cannot.
  */
private[scallama] final class RequestConstraints(prompts: PromptEncoder, template: Option[ChatTemplate], format: StrictToolFormat, vocabulary: GrammarVocabulary):
  def sampler(request: CompletionRequest): Either[Rejection, Option[ConstrainedSampler]] =
    if (request.constrainedNativeTools || request.grammar.nonEmpty) && (request.stop.nonEmpty || request.pastEnd) then
      Left(Rejection.InvalidInput("structured generation requires the grammar to control stopping"))
    else if request.constrainedNativeTools then request.prompt match
      case chat: Prompt.Chat if !request.bareJson && (request.grammar.isEmpty || chat.choice == ToolChoice.Auto) =>
        NativeTools(request, chat).sampler.map(Some(_))
      case _ => Left(Rejection.InvalidInput("native tool grammars require a chat tool choice and control the entire response"))
    else json(request)

  private def acceptsObject(grammar: JsonGrammar): Boolean = grammar.start.step(Array('{'.toByte)).isDefined

  private def json(request: CompletionRequest): Either[Rejection, Option[ConstrainedSampler]] =
    def canPrefill(name: String): Boolean = request.prompt match
      case chat: Prompt.Chat =>
        prompts.supportsJsonTools && chat.choice == ToolChoice.Function(name) && chat.tools.nonEmpty && request.grammar.exists(acceptsObject)
      case _ => false
    if !request.strictTool.forall(canPrefill) then Left(Rejection.Unsupported("strict arguments require a named JSON tool call with an object schema"))
    else Right(request.grammar.map { grammar =>
      (request.prompt, template) match
        case (chat: Prompt.Chat, Some(family)) if !request.bareJson =>
          ConstrainedSampler.answerWithThought(vocabulary, family, grammar, opensThought(family, chat))
        case _ => ConstrainedSampler(vocabulary, grammar, request.strictTool.isDefined)
    })

  /** Whether the prompt of an automatic choice ends inside a thought. */
  private def opensThought(family: ChatTemplate, chat: Prompt.Chat): Boolean =
    family.startsInReasoning(chat.thinking || family.alwaysThinks) || family.responseOpening(chat.messages, chat.thinking).nonEmpty

  private final class NativeTools(request: CompletionRequest, chat: Prompt.Chat):
    import StrictToolFormat.*

    private val grammars = Seq(request.autoTools.keySet, request.coderTools.keySet,
      request.gemmaTools.keySet, request.lfmTools.keySet).filter(_.nonEmpty)
    private val offered = chat.tools.flatMap(tool => ChatTemplate.functionObject(tool).flatMap(_.obj.get("name")).flatMap(_.strOpt))
    private val forced = chat.choice match
      case ToolChoice.Function(name) => Some(name)
      case _                         => None
    private val required = chat.choice == ToolChoice.Required
    private val multiple = request.parallelToolCalls && forced.isEmpty

    def sampler: Either[Rejection, ConstrainedSampler] =
      val names = grammars.head
      val matching = matches(names)
      for
        _      <- Either.cond(grammars.size == 1, (), Rejection.InvalidInput("a request must use a single native tool grammar format"))
        _      <- Either.cond(matching, (), Rejection.InvalidInput("tool grammars must match the offered candidates or the named function"))
        _      <- Either.cond(!multiple || format.allowsParallel, (), Rejection.Unsupported("this template does not support parallel strict tool calls"))
        _      <- Either.cond(!required || format.allowsParallel, (),
                    Rejection.Unsupported("this template cannot select a required tool from several constrained candidates"))
        _      <- names.find(!format.validName(_)).map(name => Rejection.InvalidInput(format.nameProblem(name))).toLeft(())
        result <- select
      yield result

    private def matches(names: Set[String]): Boolean =
      forced match
        case Some(name) => names == Set(name) && offered.count(_ == name) == 1
        case None       => chat.tools.size == names.size && offered.toSet == names

    private def select: Either[Rejection, ConstrainedSampler] =
      if format == Muse && request.coderTools.nonEmpty then
        Right(ConstrainedSampler.muse(vocabulary, request.coderTools, forced, multiple, required, request.grammar))
      else if format.mistral && request.autoTools.isEmpty then
        Left(Rejection.InvalidInput("This Mistral format needs JSON tool grammars"))
      else if (request.grammar.isEmpty || format.mistral) && !request.autoTools.values.forall(acceptsObject) then
        Left(Rejection.InvalidInput("tool grammars must accept object arguments"))
      else request.grammar.fold(calls)(answerOrCall)

    private def calls: Either[Rejection, ConstrainedSampler] =
      def inThought = template.exists(opensThought(_, chat))
      format match
        case QwenJson | LlamaJson | Mistral | MistralCall
            if request.autoTools.nonEmpty && (forced.isEmpty || format == MistralCall || prompts.reasonsBeforeCall(chat)) =>
          template.flatMap { family =>
            val named = forced.filter(_ => format == MistralCall && !prompts.reasonsBeforeCall(chat))
            ConstrainedSampler.automatic(vocabulary, family, request.autoTools, chat.thinking, multiple, chat.choice.demandsCall, named)
          }.toRight(Rejection.Unsupported("automatic JSON tool grammars require a native JSON tool template"))
        case GraniteXml | CoderXml if request.coderTools.nonEmpty =>
          Right(ConstrainedSampler.coder(vocabulary, request.coderTools, forced, multiple, granite = format == GraniteXml,
            inThought = inThought, required = required, thoughts = template.exists(_.thoughtMarkers.nonEmpty)))
        case Gemma if request.gemmaTools.nonEmpty =>
          Right(ConstrainedSampler.gemma(vocabulary, request.gemmaTools, forced, multiple, required, inThought))
        case Lfm2Moe if request.lfmTools.nonEmpty =>
          Right(ConstrainedSampler.lfm2Moe(vocabulary, request.lfmTools, forced, multiple, required, inThought))
        case _ => Left(Rejection.Unsupported("the tool grammar does not match this model's native tool template"))

    private def answerOrCall(answer: JsonGrammar): Either[Rejection, ConstrainedSampler] =
      template.flatMap { family =>
        ConstrainedSampler.answerOrCall(vocabulary, family, answer, request.autoTools, request.coderTools, request.gemmaTools,
          thinking = chat.thinking || family.alwaysThinks, multiple = multiple,
          inThought = opensThought(family, chat), lfm = request.lfmTools)
      }.toRight(Rejection.Unsupported("an output schema together with tools needs a model whose call marker is one token of its vocabulary"))
