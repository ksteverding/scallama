package scallama

import scallama.backend.KvCacheType
import scallama.sampling.{CoderToolGrammar, GemmaToolGrammar, JsonGrammar, Lfm2MoeToolGrammar, MuseToolGrammar, SamplingParams, SamplingRange}
import scallama.tokenizer.{ChatTemplate, Message, ReasoningEffort, SampledText, ToolChoice}
import scallama.tokenizer.templates.{Qwen3Coder, Qwen3CoderXml}
import scala.annotation.unroll

/** The native call notation selected from the model's chat template.
  *
  * @param constrains whether calls of the notation can be held to names and schemas
  */
enum StrictToolFormat(val allowsParallel: Boolean, val constrains: Boolean = true):
  case Unsupported extends StrictToolFormat(false, constrains = false)
  case LlamaJson extends StrictToolFormat(false)
  case QwenJson extends StrictToolFormat(true)
  /** NemoChonk: a named call is opened up to and with the brace of its arguments. */
  case Mistral extends StrictToolFormat(true)
  /** The Mistral files: the grammar holds a named call from its marker on, as an ID, a list delimiter or the brace is still to be generated. */
  case MistralCall extends StrictToolFormat(true)
  case CoderXml extends StrictToolFormat(true)
  case GraniteXml extends StrictToolFormat(true)
  case Gemma extends StrictToolFormat(true)
  case Muse extends StrictToolFormat(true)
  case Lfm2Moe extends StrictToolFormat(true)

  /** Inkling 2: nothing holds its calls, and its reader can keep the first call of a turn alone. */
  case Inkling extends StrictToolFormat(false, constrains = false)

  /** Whether the reader of the notation can end a turn for the client with its first call, where no grammar holds the model to one. */
  private[scallama] def keepsFirstCall: Boolean = this == Muse || this == Inkling

  private[scallama] def mistral: Boolean = this == Mistral || this == MistralCall

  private[scallama] def validName(name: String): Boolean = this match
    case CoderXml | GraniteXml => CoderToolGrammar.validName(name)
    case Gemma                 => GemmaToolGrammar.validName(name)
    case QwenJson | LlamaJson | Mistral | MistralCall => name.matches("[A-Za-z0-9_-]{1,64}")
    case Muse                  => MuseToolGrammar.validName(name)
    case Lfm2Moe               => Lfm2MoeToolGrammar.validName(name)
    case Unsupported | Inkling => false

  /** What a name has to be for this template's constrained tools, in words, and what a user is told of a name that is not. */
  private[scallama] def nameRule: String = this match
    case CoderXml | GraniteXml => "1 to 64 characters, with no '<', '>' or line break and no space at either end"
    case Gemma                 => "1 to 64 characters: letters, digits, '_', '-' and '.'"
    case QwenJson | LlamaJson | Mistral | MistralCall => "1 to 64 characters: letters, digits, '_' and '-'"
    case Muse                  => "1 to 64 letters, digits, '_', '-' and '.', and not 'self', 'user' or 'commentary'"
    case Lfm2Moe               => "1 to 64 characters: letters, digits, '_', '-' and '.'"
    case Unsupported | Inkling => "this template has no constrained tools"

  private[scallama] def nameProblem(name: String): String = s"the tool name '$name' cannot be constrained on this template: it has to be $nameRule"

object StrictToolFormat:
  def from(template: ChatTemplate): StrictToolFormat = template match
    case ChatTemplate.Llama3          => LlamaJson
    case t: ChatTemplate.Qwen3Family if t.toolSyntax.exists(_.jsonArguments) => QwenJson
    case t: ChatTemplate.Qwen3Family if t.toolSyntax.contains(Qwen3CoderXml) => CoderXml
    case _: Qwen3Coder | scallama.tokenizer.templates.Nemotron => CoderXml
    case ChatTemplate.Granite4        => GraniteXml
    case _: ChatTemplate.Gemma4Family => Gemma
    case t: ChatTemplate.MuseGlimmer if t.toolSyntax.isDefined => Muse
    case t: scallama.tokenizer.templates.Mistral if t.tools => MistralCall
    case _: scallama.tokenizer.templates.Lfm2MoeTemplate => Lfm2Moe
    case _: ChatTemplate.NemoChonk    => Mistral
    case _: ChatTemplate.Inkling2     => Inkling
    case _                            => Unsupported

/** What to generate from. */
enum Prompt:
  /** A conversation, rendered with the model's chat template. `tools` are the functions the
    * model may call, as OpenAI tool objects, and `choice` says whether it has to call one.
    */
  case Chat(messages: Seq[Message], thinking: Boolean = false, tools: Seq[ujson.Value] = Nil, choice: ToolChoice = ToolChoice.Auto,
      reasoningEffort: Option[ReasoningEffort] = Some(ReasoningEffort.Medium))

  /** Text passed to the model as is. Special-token text is recognized. */
  case Raw(text: String)

/** @param pastEnd goes on where the model would end its text, to `maxTokens` or a full
  *                context: for measuring, where a request that ends leaves the others fewer
  *                together
  * @param grammar restricts the answer to prefixes of a schema-valid JSON value. LFM2.5 reasons
  *                before the JSON. Use Chat.said(engine.reader(chat), result).content to read the answer.
  *                With grammars for an automatic choice of tools the answer is held to it, or is a call
  * @param strictTool a named tool whose native template pre-fills the opening argument
  *                   brace. A reasoning turn returns the reasoning and native call envelope. Otherwise
  *                   the returned text is its argument JSON, including that brace
  * @param autoTools argument grammars for an automatic choice, keyed by every offered name.
  *                  The returned text is an ordinary answer or a complete native call envelope.
  * @param coderTools native XML grammars for Granite, Qwen3-Coder or Muse Glimmer.
  * @param gemmaTools native Gemma argument grammars keyed by offered function name.
  * @param parallelToolCalls let a constrained automatic or required choice emit successive calls.
  * @param oneCall the reader keeps the first call of the turn alone, where no grammar holds the model to one
  */
final case class CompletionRequest(
    prompt: Prompt,
    sampling: SamplingParams = SamplingParams(),
    maxTokens: Int = Int.MaxValue,
    stop: Seq[String] = Nil,
    pastEnd: Boolean = false,
    grammar: Option[JsonGrammar] = None,
    strictTool: Option[String] = None,
    autoTools: Map[String, JsonGrammar] = Map.empty,
    coderTools: Map[String, CoderToolGrammar] = Map.empty,
    @unroll gemmaTools: Map[String, GemmaToolGrammar] = Map.empty,
    @unroll lfmTools: Map[String, Lfm2MoeToolGrammar] = Map.empty,
    parallelToolCalls: Boolean = false,
    /** A client's name for a shared cache: with shared pages a slot's pages and history
      * are reused only by requests that carry the same salt, so one client cannot learn
      * another's prompt from `cached_tokens` or from the time a shared prefix saves. No salt
      * is the empty salt, shared by every request that omits it.
      */
    cacheSalt: String = "",
    /** The `k` most likely alternatives to report with each generated token, 0 to 20; None to report none. */
    @unroll logProbs: Option[Int] = None,
    @unroll oneCall: Boolean = false,
):
  def constrainedNativeTools: Boolean = autoTools.nonEmpty || coderTools.nonEmpty || gemmaTools.nonEmpty || lfmTools.nonEmpty

  /** The response is one JSON value as it stands, with no calls or reasoning to read out of it. */
  private[scallama] def bareJson: Boolean = strictTool.nonEmpty || grammar.nonEmpty && !constrainedNativeTools && (prompt match
    case chat: Prompt.Chat => !chat.thinking
    case _: Prompt.Raw     => true)

  /** What holds the answer, where it is a JSON value, alone or beside tools. */
  private[scallama] def jsonAnswer: Option[JsonGrammar] = grammar.filter(_ => strictTool.isEmpty)

  /** The argument-only JSON shortcut needs a prefilled brace. A request that reasons must
    * deliver a complete native envelope to the reader, just like a choice among several names.
    * Any other bare JSON starts at the first token, so its prompt opens no reasoning before it.
    */
  private[scallama] def nativeEnvelope(format: StrictToolFormat, reasons: Prompt.Chat => Boolean, reasonsBeforeJson: Boolean = false): CompletionRequest =
    (prompt, strictTool, grammar) match
      case (chat: Prompt.Chat, Some(name), Some(schema)) if chat.choice == ToolChoice.Function(name) && !constrainedNativeTools &&
          (format == StrictToolFormat.MistralCall || (format == StrictToolFormat.QwenJson || format == StrictToolFormat.Mistral) && reasons(chat)) =>
        copy(strictTool = None, grammar = None, autoTools = Map(name -> schema))
      case (chat: Prompt.Chat, _, Some(_)) if !constrainedNativeTools =>
        val thinking = reasonsBeforeJson && strictTool.isEmpty
        if chat.choice == ToolChoice.Never then copy(prompt = chat.copy(tools = Nil, choice = ToolChoice.Auto, thinking = thinking))
        else if thinking == chat.thinking then this
        else copy(prompt = chat.copy(thinking = thinking))
      case _ => this

  /** A repeated call is retried without tools. Generation and both readers use the same prompt,
    * with optional reasoning closed if the schema now controls the whole answer.
    */
  private[scallama] lazy val withoutTools: CompletionRequest =
    val retry = prompt match
      case chat: Prompt.Chat => chat.copy(tools = Nil, thinking = grammar.isEmpty && chat.thinking)
      case raw: Prompt.Raw   => raw
    copy(prompt = retry, autoTools = Map.empty, coderTools = Map.empty, gemmaTools = Map.empty, lfmTools = Map.empty, parallelToolCalls = false)

  private[scallama] def automaticNativeTools: Boolean = prompt match
    case chat: Prompt.Chat => constrainedNativeTools && chat.choice == ToolChoice.Auto
    case _                 => false

private[scallama] object RequestValidation:
  def sampling(params: SamplingParams): Either[Rejection, Unit] =
    SamplingRange.of(params.temperature, params.topK, params.topP, params.minP)
      .map(range => Rejection.InvalidInput(s"${range.field} must be ${range.requirement}")).toLeft(())

/** Why an answer ended. A cut answer is `length` to an HTTP client whichever limit cut it,
  * as the OpenAI protocol has it; the command line tells the two apart, because what lifts
  * the one does not lift the other.
  *
  * @param tag the `finish_reason` of the OpenAI protocol
  */
enum FinishReason(val tag: String):
  /** The model ended its text, or a stop string did. */
  case Stop extends FinishReason("stop")

  /** The request's own limit of tokens is spent. */
  case Length extends FinishReason("length")

  /** The context is full: there is no position left for another token. */
  case Context extends FinishReason("length")

final case class CompletionResult(
    sampled: SampledText,
    finish: FinishReason,
    promptTokens: Int,
    cachedTokens: Int,
    completionTokens: Int,
    promptMillis: Double,
    generationMillis: Double,
    queueMillis: Double,
    firstTokenMillis: Double,
    draftedTokens: Int,
    acceptedDraftTokens: Int,
    leftOut: Int,
    held: Int,
    logProbs: Seq[TokenLogProb],
    /** A consumed call stop completes a call even though its text never reached the reader. */
    stoppedBy: Option[Int],
    /** The stop string that ended the answer, where one did. */
    stopSequence: Option[String],
):
  export sampled.{text, specials}

  def tokensPerSecond: Double = if generationMillis > 0 then completionTokens / generationMillis * 1000 else 0

object CompletionResult:
  def apply(text: String | SampledText, finish: FinishReason, promptTokens: Int, cachedTokens: Int, completionTokens: Int,
      promptMillis: Double, generationMillis: Double, queueMillis: Double = 0, firstTokenMillis: Double = 0,
      draftedTokens: Int = 0, acceptedDraftTokens: Int = 0, leftOut: Int = 0, held: Int = 0,
      logProbs: Seq[TokenLogProb] = Nil, stoppedBy: Option[Int] = None, stopSequence: Option[String] = None): CompletionResult =
    val sampled = text match
      case plain: String => SampledText(plain)
      case known: SampledText => known
    new CompletionResult(sampled, finish, promptTokens, cachedTokens, completionTokens, promptMillis, generationMillis,
      queueMillis, firstTokenMillis, draftedTokens, acceptedDraftTokens, leftOut, held, logProbs, stoppedBy, stopSequence)

  /** A string replacement starts a transcript with no sampled controls. */
  extension (r: CompletionResult)
    def copy(text: String, finish: FinishReason = r.finish, promptTokens: Int = r.promptTokens,
        cachedTokens: Int = r.cachedTokens, completionTokens: Int = r.completionTokens, promptMillis: Double = r.promptMillis,
        generationMillis: Double = r.generationMillis, queueMillis: Double = r.queueMillis, firstTokenMillis: Double = r.firstTokenMillis,
        draftedTokens: Int = r.draftedTokens, acceptedDraftTokens: Int = r.acceptedDraftTokens, leftOut: Int = r.leftOut,
        held: Int = r.held, logProbs: Seq[TokenLogProb] = r.logProbs, stoppedBy: Option[Int] = r.stoppedBy,
        stopSequence: Option[String] = r.stopSequence): CompletionResult =
      CompletionResult(text, finish, promptTokens, cachedTokens, completionTokens, promptMillis, generationMillis,
        queueMillis, firstTokenMillis, draftedTokens, acceptedDraftTokens, leftOut, held, logProbs, stoppedBy, stopSequence)

  /** The exported `text` and `specials`, with the other fields, in the original pattern. */
  def unapply(r: CompletionResult) =
    (r.text, r.finish, r.promptTokens, r.cachedTokens, r.completionTokens, r.promptMillis, r.generationMillis, r.queueMillis,
      r.firstTokenMillis, r.draftedTokens, r.acceptedDraftTokens, r.leftOut, r.held, r.logProbs, r.stoppedBy, r.stopSequence, r.specials)

/** A text as a vector of length one, and how many tokens the text had. */
final case class Embedding(vector: Array[Float], tokens: Int)

/** Why the engine did not carry out a request. A caller has to reckon with each of these, so
  * they are values it gets back, not exceptions; exceptions are left for what should not happen
  * (a failing device, a consumer that throws).
  *
  * @param code a short name for programs, as in the `code` field of an HTTP error
  */
enum Rejection(val code: String, val message: String):
  case ContextOverflow(needed: Int, available: Int)
      extends Rejection("context_length_exceeded", s"prompt needs $needed tokens but the context holds $available")

  /** A text longer than the most a reading of the whole text takes in one pass: no larger
    * context lifts that.
    */
  case PassOverflow(needed: Int, most: Int)
      extends Rejection("context_length_exceeded", s"the text is $needed tokens, and the most this model reads in one pass is $most (a larger --context does not change that)")

  case ImageContextOverflow(minimum: Long, available: Int)
      extends Rejection("context_length_exceeded", s"image prompt needs at least $minimum positions but the context holds $available")

  /** A rendered prompt longer than the server's prompt limit allows. */
  case PromptOverflow(units: Long, maximum: Int)
      extends Rejection("context_length_exceeded", s"rendered prompt has $units UTF-16 units, maximum $maximum")

  /** An image or a sound that cannot be read, or a prompt that does not fit together. */
  case InvalidInput(reason: String) extends Rejection("invalid_input", reason)

  /** Something this model, or this way of running it, cannot do. */
  case Unsupported(what: String) extends Rejection("unsupported", what)

  case EmptyPrompt extends Rejection("invalid_request", "prompt is empty")

  case Budget(reason: String) extends Rejection("embedding_budget_exceeded", reason)
  case Busy extends Rejection("server_busy", "the server is busy")
  case ResponseSize extends Rejection("response_too_large", "the generated response exceeds the available host memory")
  case RequestTimeout extends Rejection("request_timeout", "the request made no progress within its work time")
  case QueueTimeout extends Rejection("queue_timeout", "the request expired while waiting for the engine")

  case OutOfMemory(reason: String) extends Rejection("out_of_memory", reason)
  case DeviceFailed(reason: String) extends Rejection("device_unavailable", reason)

  /** No sequence slot can be made and none is free: retry when work has left the engine. */
  case NoCapacity(reason: String) extends Rejection("capacity_exhausted", reason)

  case Closed extends Rejection("engine_closed", "the engine is closed")

/** Where a model is computed. */
enum Device(val id: String):
  /** An NVIDIA GPU, through CUDA. */
  case Cuda extends Device("cuda")

  /** The reference implementation on the processor: slow, and exact. */
  case Cpu extends Device("cpu")

  /** Select CUDA for a visible card. A text encoder can also run on the processor. */
  case Auto extends Device("auto")

object Device:
  def default: Device = sys.env.get("SCALLAMA_BACKEND").fold(Device.Auto)(id => parse(id).fold(msg => throw IllegalArgumentException(msg), identity))

  def parse(id: String): Either[String, Device] =
    values.find(_.id == id).toRight(s"unknown backend '$id' (one of: ${values.map(_.id).mkString(", ")})")

/** @param parallel           most sequences decoded at the same time (1 to 32); each one that is
  *                           actually used gets its own key/value cache
  * @param stableHistory      keep earlier assistant turns as they were generated, so a
  *                           conversation is reused from the cache in full; see
  *                           [[scallama.tokenizer.ChatTemplate.render]]
  * @param draftModel         a small model with the same vocabulary, used for speculative
  *                           decoding; requires `parallel = 1`
  * @param draftLength        most tokens proposed per round, bounded by the verifier batch
  * @param draftMinConfidence minimum plain softmax probability of the draft's most likely token before it draws a proposal
  * @param assistantModel     a Gemma 4 assistant GGUF, or auto for a bundled decoder or a prediction layer in the model's file
  * @param assistantMinConfidence minimum proposal confidence for a native assistant
  * @param projector          the file with the image encoder; by default the one an Ollama
  *                           model comes with
  * @param ngramTable         a file or model with the n-gram table of a Qwen4 whose own file
  *                           leaves it out
  * @param imageTokens        most positions an image takes in the context, for models that
  *                           read images in order; larger pictures are reduced
  * @param imageMinTokens     and the fewest; smaller pictures are enlarged
  * @param kvCacheType        the engine's choice by default: blockwise Q8 where the context does
  *                           not fit the device in native precision and nothing asked for needs
  *                           that (`needsNativeKv`), native precision otherwise; `Native` or
  *                           `Q8` to say which
  * @param stableBatching      select canonical Q4 rows on eligible CUDA engines and stable shapes for ordinary text requests.
  *                           Text encoders process one input at a time on the chosen backend.
  * @param prefixSharing      override the engine's choice of shared KV pages: None lets the engine choose
  * @param preparing          hears how loading gets on (kernels, weights, measurements); silent by default
  * @param thoroughCalibration measure every way the backend could compute, not only as much as
  *                           it takes to choose; slower to load, for the `bench` report
  * @param contextAsFits      have the engine choose the context in place of `contextSize`: all the
  *                           model was trained for, as far as the device's memory takes a
  *                           sequence, keeping every expert resident when possible beside the initial KV
  *                           allocation (`Engine.slotContext`, `Engine.residentContext`)
  * @param pastContext        a sequence that outgrows its context, or the memory there is for it,
  *                           goes on with its oldest part behind its beginning left out, where
  *                           the model allows it (`model.SessionCache`); without it the answer ends there
  * @param pagesOut           whether such a sequence keeps what it cannot hold in a pool of pages out of
  *                           the card and brings back what it looks at, rather than forget it; None for
  *                           the engine's own choice (`model.SessionCache.PagesOut`)
  * @param gpu                which of the machine's GPUs computes, counted from 0 in CUDA's order: the fastest first, or
  *                           by their place on the bus where `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set, as `nvidia-smi` counts
  * @param assistantAsComes    use a compatible decoder packaged with the model, or the prediction layer of a dense
  *                           Qwen3.5 file, when the layout permits it.
  *                           Qwen4 prediction requires `assistantModel = Some("auto")` on one slot.
  *                           An explicit `draftModel` or `assistantModel` takes precedence.
  * @param parkedBytes        host memory for the store of parked conversations (docs/design.md, "Parked
  *                           conversations"): None for the engine's own choice from what the host has, which
  *                           is how `serve` runs; 0 for no store, which is how everything else runs
  * @param chooseSplitDraftWidth let a split target choose across all verifier rows when draftLength has its default value
  * @param chooseSplitDraftConfidence let a split target price proposals without a confidence cutoff when draftMinConfidence has its default value
  * @param adapting           whether the backend may compare its choices for a few requests at work and keep
  *                           the faster (`cuda/Adaptive`), and whether a server weighs by its own times what
  *                           parking a conversation costs (docs/design.md, "Parked conversations"): without it
  *                           whatever came back is parked. `tune`, which compares choices itself, turns it off
  */
final case class EngineOptions(
    device: Device = Device.default,
    contextSize: Int = EngineOptions.DefaultContext,
    exact: Boolean = false,
    parallel: Int = 1,
    stableHistory: Boolean = false,
    draftModel: Option[String] = None,
    draftLength: Int = EngineOptions.DefaultDraftLength,
    draftMinConfidence: Double = EngineOptions.DefaultDraftConfidence,
    projector: Option[String] = None,
    ngramTable: Option[String] = None,
    imageTokens: Int = EngineOptions.DefaultImageTokens,
    imageMinTokens: Int = 256,
    measuring: scallama.backend.Measuring = scallama.backend.Measuring.AsKept,
    @unroll kvCacheType: KvCacheType = KvCacheType.Auto,
    @unroll prefixSharing: Option[Boolean] = None,
    @unroll assistantModel: Option[String] = None,
    @unroll assistantMinConfidence: Double = 0.0,
    @unroll stableBatching: Boolean = false,
    @unroll preparing: scallama.backend.Preparing = scallama.backend.Preparing.Silent,
    @unroll adapting: Boolean = true,
    @unroll contextAsFits: Boolean = false,
    @unroll gpu: Int = 0,
    @unroll assistantAsComes: Boolean = false,
    @unroll pastContext: Boolean = false,
    @unroll pagesOut: Option[Boolean] = None,
    @unroll parkedBytes: Option[Long] = Some(0L),
    @unroll chooseSplitDraftWidth: Boolean = true,
    @unroll chooseSplitDraftConfidence: Boolean = true,
    /** Whether the engine may draft from a request's own text where that pays (`PromptLookup.chosen`). */
    @unroll promptLookup: Boolean = true,
):
  private[scallama] def splitDraftWidth: Int =
    val maximum = model.Transformer.MaxLogitRows - 1
    if chooseSplitDraftWidth && draftLength == EngineOptions.DefaultDraftLength then maximum else draftLength.min(maximum)
  private[scallama] def splitDraftConfidence: Double =
    if chooseSplitDraftConfidence && draftMinConfidence == EngineOptions.DefaultDraftConfidence then 0.0 else draftMinConfidence

  /** What keeps the conversations of this engine from being parked in host memory when
    * their slots are taken (`parkedBytes`; docs/design.md, "Parked conversations"): nothing
    * if they can be. A small model that drafts has a cache of its own that would have to be
    * parked with the conversation's, and only a cache every layer of which holds every
    * position of a text in order is copied out and back by pages, with the states of a model that has recurrent ones.
    */
  private[scallama] def parkingUnmet(config: model.ModelConfig, drafting: Boolean, sharing: Boolean): Seq[String] =
    Seq(
      (pastContext && !sharing) -> "a text that goes on past its context",
      drafting               -> "a small model that drafts ahead",
      !(config.allowsSharedKv || config.goesByStates) -> "a model whose attention is not causal over all of its text (a window, borrowed keys)",
    ).collect { case (true, what) => what }

  /** Whether the ordinary scheduler replays full passes with the selected KV format. */
  private[scallama] def naturalPasses(config: model.ModelConfig, stable: Boolean, speculating: Boolean): Boolean =
    !stable && parallel == 1 && device != Device.Cpu && !exact && kvCacheType != KvCacheType.Q8 &&
      config.causal && !config.remembers && config.experts.isEmpty && !speculating

  /** What shared pages disable. Stable batching has its own diagnostic. */
  private[scallama] def sharingLeavesOut(config: model.ModelConfig, sharing: Boolean, cutsKv: Boolean, speculating: Boolean): Seq[String] =
    if !sharing then Seq.empty
    else
      Option.when(naturalPasses(config, stableText(config, sharing = false), speculating))("prompt replay no longer uses full-pass boundaries").toSeq ++
        Option.when(pastContext && cutsKv && config.cutsRows && !speculating)(
          "prompts longer than the slot context are rejected, and generation stops at the limit")

  /** A greedy request whose text has to repeat: one with a seed, or any under stable batching.
    * Where the arithmetic follows the width of a pass, drafts do not widen a pass with one.
    */
  private[scallama] def keepsWidth(sampling: SamplingParams): Boolean =
    sampling.temperature <= 0 && (stableBatching || sampling.seed.isDefined)

  /** The same immutable choice drives the CUDA singleton family and scheduler. */
  private[scallama] def stableText(config: model.ModelConfig, sharing: Boolean): Boolean =
    stableBatching && !config.architecture.textEncoder && stableUnmet(config, sharing).isEmpty

  /** What keeps stable batching, where it was asked for, from applying to this engine:
    * nothing if it applies or was not asked for. The caller needs to know when the schedule
    * for repeatable answers is unavailable. The flag may still select a private cache.
    */
  private[scallama] def stableUnmet(config: model.ModelConfig, sharing: Boolean): Seq[String] =
    if !stableBatching || config.architecture.textEncoder then Seq.empty
    else
      Seq(
        (device == Device.Cpu)            -> "the CPU backend",
        exact                              -> "exact inference",
        sharing                            -> "shared KV pages",
        (kvCacheType == KvCacheType.Q8)    -> "a quantized KV cache",
        !config.causal                     -> "a model that is not causal",
        config.memory.nonEmpty             -> "a model with recurrent state",
        config.experts.nonEmpty            -> "a model with experts",
        draftModel.nonEmpty                -> "a draft model",
        assistantModel.nonEmpty            -> "a decoder requested with --assistant",
      ).collect { case (true, what) => what }

  require(contextAsFits || contextSize >= 1, "a context holds one position at least")
  require(draftModel.isEmpty || assistantModel.isEmpty, "choose either --draft or --assistant")
  require(draftLength >= 1, "draft length must be positive")
  require(Seq(draftMinConfidence, assistantMinConfidence).forall(p => p >= 0 && p <= 1), "draft confidence must be between 0 and 1")
  require(!exact || kvCacheType != KvCacheType.Q8, "exact inference requires the native full-precision KV cache")

  /** What was asked for that needs the keys and values in the native format, where the engine
    * chooses it (`KvCacheType.Auto`, `backend.KvWanted`): exact inference, stable batching, a
    * draft model or an assistant that was named. One the engine takes by itself gives way to
    * the 8-bit cache instead.
    */
  private[scallama] def targetNativeKv: Option[String] =
    Option.when(exact)("exact inference").orElse(Option.when(stableBatching)("stable batching"))
  private[scallama] def needsNativeKv: Option[String] = targetNativeKv
    .orElse(Option.when(draftModel.nonEmpty)("the draft model"))
    .orElse(Option.when(assistantModel.nonEmpty)("the assistant"))

object EngineOptions:
  /** Positions of a context where neither the user nor the engine chooses. */
  private[scallama] val DefaultContext = 4096
  private[scallama] val DefaultPort = 8080
  private[scallama] val DefaultImageTokens = 1280
  /** Requests a server decodes together where nobody says how many. */
  private[scallama] val DefaultServerSlots = 4
  private[scallama] val DefaultDraftLength = 5
  private[scallama] val DefaultDraftConfidence = 0.7
