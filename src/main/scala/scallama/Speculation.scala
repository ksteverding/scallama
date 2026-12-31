package scallama

import scallama.backend.KvCacheType
import scallama.model.ModelConfig

/** What a model says about itself that matters for speculative decoding.
  *
  * @param paired    whether the model comes with a decoder of its own that the engine drafts with (`PairedDecoder`)
  * @param generates whether the model writes text token by token; it is not an embedding or a decision model
  * @param remembers whether the model has layers with a recurrent memory, which cannot go back to an earlier
  *                  point in the text
  * @param bytes     the size of the file that holds its weights
  * @param together  whether the engine drafts with it by itself for several requests at once, in the passes that
  *                  they share (`Drafting`). It does so with a Gemma 4 assistant. An ordinary draft model takes memory
  *                  for every request, so with several slots it drafts only where it is asked for
  */
final case class SpeculationFacts(paired: Boolean, generates: Boolean, remembers: Boolean, bytes: Long, together: Boolean = false)

/** What the engine does about speculative decoding when the user named neither a draft model
  * nor an assistant.
  */
enum Speculation:
  /** The model's own assistant drafts for it. */
  case Assistant

  /** The model comes with a draft model that the engine takes by itself for one request at a time,
    * and there are several slots.
    */
  case AssistantIdle

  /** The model has no decoder of its own, and a small model of its family could draft for it.
    * That is worth telling the user.
    */
  case DraftHint

  /** Nothing: the model answers alone, as it did. */
  case Plain

object Speculation:
  /** Below this size a model is already small: a draft model saves little of a short pass, so
    * the engine does not tell the user about one. The size is that of the weights file, which is
    * known before anything is loaded. 4 GB is a model of about seven billion weights in four bits.
    */
  val WorthDrafting: Long = 4L << 30

  /** Whether the engine uses a paired decoder on its own under `options`. That needs all of
    * these: the engine was asked to choose, the user named neither a draft model nor an
    * assistant, and no setting is present that speculative decoding cannot work with or would
    * undo (exact inference, a quantized or shared cache, stable batching, the processor backend;
    * and several requests together, unless the decoder drafts for them, `together`). Without
    * the target configuration this assumes an eligible layout. Pass the target configuration
    * and media support when they are known. Checkpoint validation, the device's final KV format
    * and spare memory still decide admission.
    */
  def takesPaired(options: EngineOptions, together: Boolean = false): Boolean =
    val candidate = takesPaired(options, sharing = false, together)
    candidate && !PrefixSharing.forLayout(options, Nil, pairs = candidate).active

  def takesPaired(options: EngineOptions, together: Boolean, config: ModelConfig, hasMedia: Boolean): Boolean =
    val candidate = takesPaired(options, sharing = false, together)
    candidate && !PrefixSharing.choose(options, config, hasMedia, pairs = candidate).active

  private[scallama] def takesPaired(options: EngineOptions, sharing: Boolean, together: Boolean): Boolean =
    options.assistantAsComes && options.draftModel.isEmpty && options.assistantModel.isEmpty && layoutBlocker(options, sharing, together).isEmpty

  /** The same check without the condition on the number of requests. Where only this check
    * passes, `--parallel 1` alone would let the decoder draft.
    */
  private[scallama] def choosesPaired(options: EngineOptions, sharing: Boolean): Boolean =
    takesPaired(options, sharing, together = true)

  private[scallama] def layoutBlocker(options: EngineOptions, sharing: Boolean, together: Boolean): Option[String] =
    if !together && options.parallel != 1 then Some("this decoder needs one slot")
    else if options.device == Device.Cpu then Some("paired decoding needs CUDA")
    else if options.exact then Some("paired decoding is unavailable with exact inference")
    else if options.kvCacheType == KvCacheType.Q8 then Some("the decoder needs a native KV cache")
    else if sharing then Some("the decoder needs a private prefix")
    else Option.when(options.stableBatching)("paired decoding is unavailable with stable batching")

  /** What the engine does for `model` under `options`. A user who named a draft model or an
    * assistant has made the choice. So has a library caller that did not ask for the engine's
    * choice. These facts describe recurrent memory. The overload that takes the target
    * configuration and media support also accounts for windows, borrowed KV and the other layout
    * blockers. Both predict whether the model is eligible before checkpoint validation, format
    * selection and device admission.
    */
  def choose(model: SpeculationFacts, options: EngineOptions): Speculation =
    val blockers = Option.when(model.remembers)("recurrent memory").toSeq
    val pairs = model.paired && takesPaired(options, sharing = false, model.together)
    choose(model, options, PrefixSharing.forLayout(options, blockers, pairs).active)

  def choose(model: SpeculationFacts, options: EngineOptions, config: ModelConfig, hasMedia: Boolean): Speculation =
    val pairs = model.paired && takesPaired(options, sharing = false, model.together)
    choose(model, options, PrefixSharing.choose(options, config, hasMedia, pairs).active)

  private[scallama] def choose(model: SpeculationFacts, options: EngineOptions, sharing: Boolean): Speculation =
    if options.draftModel.nonEmpty || options.assistantModel.nonEmpty then Plain
    else if model.paired then
      if takesPaired(options, sharing, model.together) then Assistant
      else if options.parallel > 1 && !model.together && choosesPaired(options, sharing && options.prefixSharing.contains(true)) then AssistantIdle
      else Plain
    else if options.parallel == 1 && model.generates && !model.remembers && model.bytes >= WorthDrafting &&
      !sharing && !options.stableBatching then DraftHint
    else Plain

  /** Whether the model that `ref` names comes with a draft model that `options` keep idle only
    * because they serve several requests together. This checks the layout for one slot, before
    * device admission.
    */
  def idle(ref: String, options: EngineOptions): Boolean =
    idle(ref, options, LoadParts.oneSlotPages(ref, options.copy(parallel = 1)))

  private[scallama] def idle(ref: String, options: EngineOptions, sharing: => Boolean): Boolean =
    options.parallel > 1 && choosesPaired(options, sharing = false) && PairedDecoder.of(ref).exists(_._2 == PairedDecoder.Draft) &&
      !(options.prefixSharing.contains(true) && sharing)

  /** Whether a device with `free` bytes has room for an assistant of `bytes` that the engine
    * takes on its own. That is its file twice over (its weights and what it computes in)
    * within the half of the free memory that the cache of a sequence does not grow into
    * (`Engine.cacheBudget`). A device that does not report what is free is given no assistant,
    * so nothing that started without the assistant fails to start with it.
    */
  def fits(bytes: Long, free: Option[Long]): Boolean = free.exists(_ / 4 >= bytes)
