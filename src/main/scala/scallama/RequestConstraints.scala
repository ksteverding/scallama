package scallama

import scallama.sampling.{ConstrainedSampler, GrammarVocabulary}
import scallama.tokenizer.{ChatTemplate, ToolChoice}

/** Chooses what holds a request's answer to its schema and its calls to their tools, or says why
  * this model cannot.
  */
private[scallama] final class RequestConstraints(prompts: PromptEncoder, template: Option[ChatTemplate], format: StrictToolFormat, vocabulary: GrammarVocabulary):
  def sampler(request: CompletionRequest): Either[Rejection, Option[ConstrainedSampler]] =
    def canPrefill(name: String): Boolean = request.prompt match
      case chat: Prompt.Chat =>
        prompts.supportsJsonTools && chat.choice == ToolChoice.Function(name) && chat.tools.nonEmpty &&
          request.grammar.exists(_.start.step(Array('{'.toByte)).isDefined)
      case _ => false
    if (request.constrainedNativeTools || request.grammar.nonEmpty) && (request.stop.nonEmpty || request.pastEnd) then
      Left(Rejection.InvalidInput("structured generation requires the grammar to control stopping"))
    else if request.constrainedNativeTools then request.prompt match
      case chat: Prompt.Chat if !request.bareJson && (request.grammar.isEmpty || chat.choice == ToolChoice.Auto) => nativeConstraint(request, chat).map(Some(_))
      case _ => Left(Rejection.InvalidInput("native tool grammars require a chat tool choice and control the entire response"))
    else if !request.strictTool.forall(canPrefill) then Left(Rejection.Unsupported("strict arguments require a named JSON tool call with an object schema"))
    else Right(request.grammar.map { grammar =>
      (request.prompt, template) match
        case (chat: Prompt.Chat, Some(family)) if !request.bareJson =>
          ConstrainedSampler.answerWithThought(vocabulary, family, grammar, opensThought(family, chat))
        case _ => ConstrainedSampler(vocabulary, grammar, request.strictTool.isDefined)
    })

  private def nativeConstraint(request: CompletionRequest, chat: Prompt.Chat): Either[Rejection, ConstrainedSampler] =
    val grammars = Seq(request.autoTools.keySet, request.coderTools.keySet, request.gemmaTools.keySet, request.lfmTools.keySet).filter(_.nonEmpty)
    val names = chat.tools.flatMap { tool =>
      tool.objOpt.flatMap(_.get("function")).getOrElse(tool).objOpt.flatMap(_.get("name")).flatMap(_.strOpt)
    }
    val forced = chat.choice match
      case ToolChoice.Function(name) => Some(name)
      case _                         => None
    val required = chat.choice == ToolChoice.Required
    val multiple = request.parallelToolCalls && forced.isEmpty
    val keys = grammars.head
    val matching = forced match
      case Some(name) => keys == Set(name) && names.count(_ == name) == 1
      case None       => chat.tools.size == keys.size && names.toSet == keys

    if grammars.size != 1 then Left(Rejection.InvalidInput("a request must use a single native tool grammar format"))
    else if !matching then Left(Rejection.InvalidInput("tool grammars must match the offered candidates or the named function"))
    else if multiple && !format.allowsParallel then Left(Rejection.Unsupported("this template does not support parallel strict tool calls"))
    else if required && !format.allowsParallel then Left(Rejection.Unsupported("this template cannot select a required tool from several constrained candidates"))
    else if !keys.forall(format.validName) then Left(Rejection.InvalidInput(format.nameProblem(keys.find(!format.validName(_)).getOrElse(""))))
    else if format == StrictToolFormat.Muse && request.coderTools.nonEmpty then
      Right(ConstrainedSampler.muse(vocabulary, request.coderTools, forced, multiple, required, request.grammar))
    else if format.mistral && request.autoTools.isEmpty then
      Left(Rejection.InvalidInput("This Mistral format needs JSON tool grammars"))
    else if (request.grammar.isEmpty || format.mistral) &&
        !request.autoTools.values.forall(_.start.step(Array('{'.toByte)).isDefined) then
      Left(Rejection.InvalidInput("tool grammars must accept object arguments"))
    else if request.grammar.nonEmpty then answerOrCall(request, chat, multiple)
    else format match
      case StrictToolFormat.QwenJson | StrictToolFormat.LlamaJson | StrictToolFormat.Mistral | StrictToolFormat.MistralCall
          if request.autoTools.nonEmpty && (forced.isEmpty || format == StrictToolFormat.MistralCall || prompts.reasonsBeforeCall(chat)) =>
        template.flatMap(ConstrainedSampler.automatic(vocabulary, _, request.autoTools, chat.thinking, multiple, required || forced.nonEmpty,
          forced.filter(_ => format == StrictToolFormat.MistralCall && !prompts.reasonsBeforeCall(chat))))
          .toRight(Rejection.Unsupported("automatic JSON tool grammars require a native JSON tool template"))
      case StrictToolFormat.GraniteXml | StrictToolFormat.CoderXml if request.coderTools.nonEmpty =>
        Right(ConstrainedSampler.coder(vocabulary, request.coderTools, forced, multiple, granite = format == StrictToolFormat.GraniteXml,
          inThought = template.exists(opensThought(_, chat)), required = required, thoughts = template.exists(_.thoughtMarkers.nonEmpty)))
      case StrictToolFormat.Gemma if request.gemmaTools.nonEmpty =>
        Right(ConstrainedSampler.gemma(vocabulary, request.gemmaTools, forced, multiple, required, template.exists(opensThought(_, chat))))
      case StrictToolFormat.Lfm2Moe if request.lfmTools.nonEmpty =>
        Right(ConstrainedSampler.lfm2Moe(vocabulary, request.lfmTools, forced, multiple, required, template.exists(opensThought(_, chat))))
      case _ => Left(Rejection.Unsupported("the tool grammar does not match this model's native tool template"))

  /** Whether the prompt of an automatic choice ends inside a thought. */
  private def opensThought(family: ChatTemplate, chat: Prompt.Chat): Boolean =
    family.startsInReasoning(chat.thinking || family.alwaysThinks) || family.responseOpening(chat.messages, chat.thinking).nonEmpty

  private def answerOrCall(request: CompletionRequest, chat: Prompt.Chat, multiple: Boolean): Either[Rejection, ConstrainedSampler] =
    (for
      answer  <- request.grammar
      family  <- template
      sampler <- ConstrainedSampler.answerOrCall(vocabulary, family, answer, request.autoTools, request.coderTools, request.gemmaTools,
        thinking = chat.thinking || family.alwaysThinks, multiple = multiple,
        inThought = opensThought(family, chat), lfm = request.lfmTools)
    yield sampler).toRight(Rejection.Unsupported("an output schema together with tools needs a model whose call marker is one token of its vocabulary"))
