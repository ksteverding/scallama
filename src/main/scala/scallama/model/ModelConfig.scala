package scallama.model

import scallama.backend.{AttentionTemperature, DeltaShape, ExpertGating, ExpertRouting, Heads, MemorySize, StreamSize}
import scallama.gguf.{GgmlType, GgufFile, MetaReader}
import scala.annotation.unroll

/** Describes the mixture-of-experts feed-forward blocks of a model. Every layer has `count`
  * experts, each with `hidden` inner units. A row uses the `used` experts its router scores
  * highest.
  */
final case class ExpertShape(count: Int, used: Int, hidden: Int):
  require(used >= 1 && used <= count, s"expert_used_count is $used for $count experts")

/** The hyper-parameters of a decoder, read from GGUF metadata.
  *
  * @param attentionSoftCap the bound that attention scores approach smoothly before the softmax,
  *                  where a model has one (`Backend.attention`)
  * @param ropeAxes  for models with positions on several axes, the axis each rotary pair
  *                  rotates along: time (0), row (1) or column (2). The layer sets the rotating
  *                  width. There is one array per model: backends recognize the table by its
  *                  identity.
  * @param deepstack how many of the first layers add rows that do not come from the vocabulary
  *                  to their output
  * @param delta     the dimensions of the layers of linear attention, if the model has any
  * @param conv      the number of taps in the layers of short convolution, if the model has any
  * @param recurrent which layers are of one of these two kinds, with one entry per layer
  * @param projected the width to which the final states are projected, where a file has a
  *                  projection
  * @param decision  for a decision model, how it answers
  * @param causal    whether a token sees only the tokens before it. A model that is not causal
  *                  reads a whole text in one pass and does not generate.
  * @param perLayerInput the width of the input each layer takes for itself, in models that have
  *                  one (the small Gemma 4 ones)
  * @param headLayers how many blocks after the model's layers form a decision head of its own
  * @param layerNormEps the epsilon of affine LayerNorm in a text encoder, a decision head or an
  *                  indexer
  * @param wholeLimit an optional single-pass limit for noncausal models that do not tile
  *                  whole-text attention
  * @param streams   the residual streams of a model that keeps several, and the rank of their
  *                  mixers
  * @param indexer   what chooses the tokens a layer of attention reads, where it does not read
  *                  all of them
  * @param residualScale multiplier on attention and feed-forward results before each is added to
  *                  the residual stream
  * @param ngrams    the hashed n-gram embeddings that one layer adds to its input, where a model
  *                  has them
  * @param looping   how a looped model runs some of its layers several times, and the rest of
  *                  what its family adds; `attention` and `recurrent` then have an entry for
  *                  every call of a layer, in the order the calls run
  * @param attentionTemperature the factor on a query that grows with its position beyond the
  *                  original context
  * @param lightning the Mamba dimensions and one operation for each physical block of Nemotron-H
  * @param nemo      the widths of the dense and routed feed-forward blocks of NemoChonk
  */
final case class ModelConfig(
    architecture: Architecture,
    dim: Int,
    ffnDim: Int,
    heads: Int,
    attention: IArray[AttentionShape],
    vocabSize: Int,
    trainedContext: Int,
    normEps: Float,
    attentionScale: Float,
    embeddingScale: Float,
    logitScale: Float,
    logitSoftCap: Option[Float],
    attentionSoftCap: Option[Float] = None,
    experts: Option[ExpertShape] = None,
    ropeAxes: Option[Array[Int]] = None,
    deepstack: Int = 0,
    pooling: Option[Pooling] = None,
    delta: Option[DeltaShape] = None,
    conv: Option[Int] = None,
    recurrent: IArray[Boolean] = IArray.empty,
    projected: Option[Int] = None,
    decision: Option[DecisionHead] = None,
    causal: Boolean = true,
    perLayerInput: Option[Int] = None,
    wholeLimit: Option[Int] = None,
    headLayers: Int = 0,
    layerNormEps: Float = ModelConfig.DefaultLayerNormEps,
    yarn: Option[Yarn] = None,
    longRope: Option[LongRope] = None,
    streams: Option[StreamShape] = None,
    indexer: Option[IndexerShape] = None,
    ngrams: Option[NgramShape] = None,
    residualScale: Float = 1f,
    leadingDense: Int = 0,
    sharedExpertWidth: Option[Int] = None,
    expertRouting: ExpertRouting = ExpertRouting(),
    embeddingNorm: Boolean = false,
    postNormEps: Option[Float] = None,
    looping: Option[inkling2.Inkling2Config] = None,
    attentionTemperature: Option[AttentionTemperature] = None,
    @unroll nemo: Option[NemoConfig] = None,
    @unroll lightning: Option[LightningConfig] = None,
):
  /** With YaRN, every component of a head rotates. Multiplying both Q and K by its
    * concentration multiplies their dot product by the square of that concentration.
    * GPT-OSS's independent sink logit keeps its scale.
    */
  val queryKeyScale: Float =
    val gain = yarn.map(_.concentration).orElse(longRope.map(_.gain)).getOrElse(1.0)
    (attentionScale * gain * gain).toFloat

  /** The factor applied to query components that do not rotate. The gain of [[LongRope]]
    * applies only to the rotating components. The scale of the whole product carries the
    * square of the gain, and this factor removes it from the part that should keep its size.
    */
  def restingQueryScale: Option[Float] = longRope.map(r => (1.0 / (r.gain * r.gain)).toFloat).filter(_ != 1f)

  /** Each of these shapes needs a batch buffer to scale the components that do not rotate. */
  def restingShapes: Seq[AttentionShape] =
    if restingQueryScale.isEmpty then Nil
    else attention.toSeq.distinct.filter(s => s.rotated.exists(_ < s.headDim))

  /** The context the engine takes when it chooses. It is all the context the model was
    * trained for, or, for a model with two sets of rotary factors, the context range its
    * first set is for ([[LongRope]]). A model of experts, or one whose attention chooses
    * blocks, takes `ChosenContext` at first and grows only while all its experts fit
    * alongside it (`SlotMemory.residentContext`).
    */
  def automaticContext: Int =
    val first = if experts.nonEmpty || indexer.isDefined then trainedContext.min(ModelConfig.ChosenContext) else trainedContext
    longRope.fold(first)(_.originalContext.min(trainedContext))

  // Only a model that restores a mark on rewind can discard raw keys after pooling.
  private[model] val keepsRawKeys = indexer.isDefined && (memory.isEmpty || Indexing.fullIndex.orElse(false))

  /** The memory of the indexer for a sequence of `context` positions, when the sequence
    * outgrows what attention reads whole. The pooled keys grow with the cache. Where a
    * rewind restores a state, that state holds the raw keys of the open block (see
    * `Indexing.state`). A block of one position has no open block and needs no raw keys.
    */
  def indexMemory(context: Int): Option[MemorySize] = indexMemory(context, context)

  /** Whether a sequence of `context` positions can outgrow what attention reads whole, so that an indexer chooses its blocks. */
  private[scallama] def choosesBlocks(context: Int): Boolean = indexer.exists(context > _.exactUntil)

  /** The indexer's memory while the sequence has room for `held` of its `context` positions. */
  def indexMemory(context: Int, held: Int): Option[MemorySize] =
    indexer.filter(context > _.exactUntil).map(_.memory(held, keepsRawKeys))

  /** What a sequence of `context` positions keeps on a device in addition to its cache,
    * listed plane by plane, while it has room for `held` of them.
    */
  def statePlanes(context: Int, held: Int): Seq[Long] =
    markPlanes(context) ++
      indexer.filter(context > _.exactUntil).toSeq.flatMap(_.planes(recurrent.count(!_), held, keepsRawKeys))
  def statePlanes(context: Int): Seq[Long] = statePlanes(context, context)

  /** The part of it that a mark copies: the state of fixed size, without the pooled keys. */
  private[scallama] def markPlanes(context: Int): Seq[Long] =
    Indexing.state(this, context).toSeq.flatMap(_.devicePlanes(recurrent.count(identity)))

  def wholeText: Boolean = architecture == Architecture.GemmaEmbedding2 && !causal

  /** The model's own layers; the blocks of a decision head come after them. */
  def layers: Int = attention.length - headLayers

  /** Whether the model has layers that remember a sequence in a state of fixed size. Such
    * a state cannot be rewound to an earlier position.
    */
  def remembers: Boolean = recurrent.contains(true)

  /** Whether rows can be taken out of the middle of a sequence's keys and values and the
    * sequence continues (`SessionCache`). The model must remember the sequence through
    * attention alone, and its attention must be causal. Causal attention here includes
    * layers with a window and layers that borrow another layer's keys. Key positions must
    * use one axis, and one set of rotary factors must hold for every position. A conversation
    * of Phi's long-context files that continued past its context would leave the range its
    * set is for.
    */
  private[scallama] def cutsRows: Boolean = causal && memory.isEmpty && decision.isEmpty && ropeAxes.isEmpty && longRope.isEmpty

  /** Whether a sequence can continue only from a state kept for its recurrent layers, and from any such state. */
  private[scallama] def goesByStates: Boolean = remembers && causal && decision.isEmpty

  private[model] lazy val attentionShapes = attention.toSeq.filter(_.kvHeads > 0).map(a => Heads(heads, a.kvHeads, a.headDim, a.window)).distinct

  /** Whether independently owned KV pages can represent this model's attention. */
  private[scallama] def allowsSharedKv: Boolean = sharedKvUnmet.isEmpty

  private[scallama] def sharedKvUnmet: Seq[String] =
    Seq(
      !causal                                              -> "noncausal attention",
      memory.nonEmpty                                      -> "recurrent memory",
      decision.nonEmpty                                    -> "a decision head",
      attention.exists(_.window != ModelConfig.Unlimited)  -> "a finite attention window",
      attention.exists(_.borrowed.nonEmpty)                -> "borrowed KV",
    ).collect { case (true, what) => what }

  /** What one such layer keeps of a sequence. */
  def memory: Option[MemorySize] = delta.map(_.memory.copy(history = ngramHistory))
    .orElse(conv.map(taps => MemorySize.convolution(taps, dim)))
    .orElse(lightning.map(_.mamba.memory))
    .orElse(looping.map(c => MemorySize.convolution(c.nConv, c.nSconvChannels)))
  /** Floats of the rows an n-gram convolution keeps of a sequence. */
  private def ngramHistory: Int = ngrams.fold(0)(n => Math.multiplyExact(n.history, StreamSize.width(streams.fold(1)(_.count), dim)))

  /** Width of an input row that does not come from the vocabulary. It is the model's width
    * plus as much again for each layer that takes an addition.
    */
  val inputWidth: Int = Math.multiplyExact(dim, Math.addExact(1, deepstack))

  /** Widest query and key/value rows of any layer. */
  def qDim: Int =
    scallama.Sizes.product(attention.map(_.headDim).max, heads)(
      s"${architecture.id}.attention.head_count and the widest head width give more query values than a width can hold")
  def kvDim: Int = attention.map(_.kvWidth).max

  /** Width of the keys and values each layer caches: nothing for one that borrows them. */
  def kvWidths: IArray[Int] = attention.map(a => if a.borrowed.isDefined then 0 else a.kvWidth)

object ModelConfig:
  // Use the same affine LayerNorm epsilon for direct construction and absent metadata. Chosen, not measured.
  private inline val DefaultLayerNormEps = 1e-5f
  // Gemma 3's windows use the default base even when global layers specify another one.
  private inline val DefaultRopeBase = 10000f

  /** Marks a layer without a sliding window. */
  val Unlimited: Int = Int.MaxValue

  /** The context the engine takes by itself for a model of experts when not all its experts
    * fit on the card. Experts come first (decided on 8 December 2026). On an RTX A4000,
    * qwen3:30b took its 262,144 positions and left 0 of 6,144 experts on the card. A model
    * whose attention chooses blocks names a million positions. Where all its experts fit, it
    * takes as many positions as fit alongside them (`SlotMemory.residentContext`). `--context`
    * asks for more.
    */
  val ChosenContext: Int = 32768

  /** The axis of each rotary pair in Qwen's interleaved M-RoPE. The pairs take the axes of
    * time, row and column in turn. Once a row or column section is used up, its pairs stay on
    * the time axis. The layer's rotary dimension handles partial rotation separately.
    */
  private[scallama] def interleavedAxes(headDim: Int, sections: IArray[Int]): Array[Int] =
    Array.tabulate(headDim / 2) { pair =>
      val axis = pair % 3
      if axis != 0 && pair / 3 < sections(axis) then axis else 0
    }

  def fromGguf(g: GgufFile): ModelConfig =
    val arch = Architecture.parse(g[String]("general.architecture")).fold(msg => throw IllegalArgumentException(msg), identity)
    arch match
      case Architecture.NemoChonk    => NemoConfig.fromGguf(g)
      case Architecture.NemotronHMoe => LightningConfig.fromGguf(g)
      case _                         => Reader(g, arch).config

  /** Read the common settings in file validation order. A setting used by several checks
    * is lazy where the first check that needs it depends on the family.
    */
  private final class Reader(g: GgufFile, arch: Architecture):
    require(arch != Architecture.Dflash, "dflash is a draft model, not a model the engine runs: load the model it drafts for")
    import Architecture.*
    import AttentionShape.checkedWidth

    /** Settings of the architecture, which the file prefixes with its name. */
    private def required[A: MetaReader](name: String): A         = g[A](s"${arch.id}.$name")
    private def optional[A: MetaReader](name: String): Option[A] = g.get[A](s"${arch.id}.$name")
    private def scale(name: String): Option[Float]               = optional[Float](name).filter(_ != 0f)

    private val causal = optional[Boolean]("attention.causal").getOrElse(!arch.textEncoder)
    require(arch != Lfm3 || (causal && optional[IArray[Int]]("attention.causal").isEmpty),
      "LFM3 with attention.causal=false or per-layer causality is unsupported: its layers require individual attention masks")
    require(arch != Gemma3 || causal,
      "this is a Gemma 3 embedding model (gemma3.attention.causal is false), such as embeddinggemma:300m, and the engine does not run its two-way windows and dense output layers: embeddinggemma-2:740m is an embedding model that runs.")
    require(!arch.textEncoder || !causal, "a BERT embedding encoder requires bidirectional attention")

    private val dim = required[Int]("embedding_length")
    require(!arch.denseFirst || dim > 0, s"${arch.id}.embedding_length is $dim, where the model needs a positive width")
    // A turned weight is transformed one block at a time along its input. If a width is not
    // a whole number of blocks, the last values would only have their signs applied.
    g.get[Int]("prism.hadamard.block_size").foreach { block =>
      require(block > 0 && Integer.bitCount(block) == 1, s"Hadamard block_size must be a positive power of two, got $block")
      val turnedNames = g.get[IArray[String]]("prism.hadamard.weight_names").fold(Set.empty[String])(_.toSet)
      for tensor <- g.tensors.values if turnedNames(tensor.name) do
        require(tensor.cols % block == 0, s"${tensor.name} has an input width of ${tensor.cols}, which is not a multiple of the Hadamard block of $block")
      if g.get[IArray[String]]("prism.hadamard.inverse_weight_names").exists(_.nonEmpty) then
        require(dim % block == 0, s"the token embeddings have a width of $dim, which is not a multiple of the Hadamard block of $block")
    }
    // A looped model's file gives the count once for every layer, the same for all.
    private val looped = arch == Inkling2Loop
    private val heads = optional[IArray[Int]]("attention.head_count").filter(each => looped && each.nonEmpty).fold(required[Int]("attention.head_count"))(_.max)
    require(heads > 0, s"${arch.id}.attention.head_count is $heads, where the model needs at least one head")

    // The target model stops before the optional prediction blocks. They use their own cache.
    private val layers =
      val declaredLayers  = required[Int]("block_count")
      val predictedLayers = optional[Int]("nextn_predict_layers").getOrElse(0)
      require(declaredLayers >= 0 && predictedLayers >= 0,
        s"${arch.id}.block_count is $declaredLayers and nextn_predict_layers is $predictedLayers, where neither can be negative")
      declaredLayers - predictedLayers
    require(layers > 0, s"${arch.id}.block_count leaves $layers layers after nextn_predict_layers, where the model needs at least one")
    private val flint = Option.when(arch == Flint)(FlintConfig(g, layers))

    // Every layer the model says it runs must be in the tensor directory. A count read from
    // metadata alone must not size per-layer arrays. A block listed for another purpose must
    // not stand in for a missing layer.
    private val coreTensor = arch match
      case _ if arch.textEncoder => "attn_output_norm.weight"
      case Inkling2Loop          => "ffn_norm.weight"
      case Qwen4                 => "hc_attn_norm.weight"
      case _                     => "attn_norm.weight"
    (0 until layers).find(l => g.tensorOpt(s"blk.$l.$coreTensor").isEmpty).foreach { l =>
      throw IllegalArgumentException(s"${arch.id}.block_count says $layers layers, where the file has no tensors for layer $l")
    }

    private val routed = Option.when(arch.denseFirst) {
      val count = required[Int]("expert_count")
      require(count > 0, s"${arch.id}.expert_count is $count, where the model needs at least one expert")
      val used = required[Int]("expert_used_count")
      require(used >= 1 && used <= count, s"${arch.id}.expert_used_count is $used for $count experts")
      val width = required[Int]("expert_feed_forward_length")
      require(width > 0, s"${arch.id}.expert_feed_forward_length is $width, where the experts need a positive width")
      ExpertShape(count, used, width)
    }
    private val lfm2 = routed.collect { case shape if arch == Lfm2Moe => Lfm2MoeConfig(g, layers, dim, heads, shape) }

    /** The largest value any layer of a looped model has; its file may give it layer by layer (`Inkling2Config`). */
    private def widest(name: String): Int =
      optional[IArray[Int]](name).filter(each => looped && each.nonEmpty).fold(required[Int](name))(_.take(layers).max)
    // Read last: what every model says is checked before what the family adds.
    private lazy val looping = Option.when(looped)(inkling2.Inkling2Config.fromGguf(g).fold(why => throw IllegalArgumentException(why), identity))
    // A looped model runs some of its layers several times, so a sequence keeps keys and
    // values for every call. `Inkling2Config` holds the rest of what that means.
    private val slots =
      if looped then
        val passes = required[Int]("loop.count")
        val start  = required[Int]("loop.start")
        val end    = required[Int]("loop.end")
        require(passes >= 1 && start >= 0 && end >= start && end <= layers,
          s"${arch.id}.loop.count is $passes over layers $start until $end, which is not a loop inside the model's $layers layers")
        try Math.addExact(layers, Math.multiplyExact(passes - 1, end - start))
        catch case _: ArithmeticException =>
          throw IllegalArgumentException(s"${arch.id}.loop.count and loop.end size more layer visits than a count can hold")
      else layers

    private def listed(name: String): Option[IArray[Int]] =
      optional[IArray[Int]](name).map { values =>
        require(values.length >= layers, s"$name has ${values.length} entries, fewer than the model's $layers layers")
        values.take(layers)
      }

    /** A setting that is either one number for all layers or a list with one entry per block. */
    private def perLayer(name: String): Option[IArray[Int]] =
      optional[Int](name).map(IArray.fill(layers)(_)).orElse(listed(name))

    private val delta = optional[Int]("ssm.state_size").map { headDim =>
      val shape = DeltaShape(required[Int]("ssm.group_count"), required[Int]("ssm.time_step_rank"), headDim, required[Int]("ssm.conv_kernel"), sigmoidGate = arch == Qwen4)
      require(required[Int]("ssm.inner_size") == shape.valueDim, "the value heads of linear attention do not add up to its inner size")
      shape
    }
    private val conv = optional[Int]("shortconv.l_cache")
    require(conv.forall(_ > 0), "shortconv.l_cache must be a positive tap count")
    private lazy val declaredKv = perLayer("attention.head_count_kv")

    // Which layers are linear attention. Either the file lists them, or every layer except
    // each n-th is a linear-attention layer. In LFM, the layers without key/value heads are
    // convolutions.
    private val recurrentLayers = delta match
      case None => IArray.tabulate(layers)(l => conv.isDefined && declaredKv.exists(_(l) == 0))
      case Some(_) =>
        perLayer("attention.recurrent_layers").map(_.map(_ != 0)).getOrElse {
          val interval = optional[Int]("full_attention_interval").getOrElse(4)
          require(interval > 0, s"${arch.id}.full_attention_interval is $interval, where it must be positive")
          IArray.tabulate(layers)(l => (l + 1) % interval != 0)
        }
    // Every call of a looped layer keeps its own convolution state for the pass it runs in.
    // That state cannot be rewound to an earlier position with the sequence.
    private val recurrent = if looped then IArray.fill(slots)(true) else recurrentLayers
    GroupedValues.check(g, arch, delta, recurrent)

    private val residualScale = scale("residual_scale").getOrElse(1f)
    require(residualScale == 1f || arch == Granite,
      s"The engine cannot apply a residual scale of $residualScale to a ${arch.id} model.")
    require(residualScale.isFinite && residualScale > 0f,
      s"The residual scale must be finite and positive. The file gives $residualScale.")

    private val headDim =
      if arch == Flint then
        val width = required[Int]("attention.key_length")
        require(width > 0, s"${arch.id}.attention.key_length is $width, where a head needs a positive width")
        val valueWidth = required[Int]("attention.value_length")
        require(valueWidth == width, s"${arch.id}.attention.value_length is $valueWidth, where the key length is $width")
        width
      else optional[Int]("attention.key_length").getOrElse(dim / heads)
    private val kvHeads =
      if arch == Flint then
        lazy val count = required[Int]("attention.head_count_kv")
        IArray.fill(layers)(count)
      else declaredKv.getOrElse(IArray.fill(layers)(heads))

    /** A layer of attention needs its own key/value heads and a whole number of query heads
      * for each one. A recurrent layer caches none, and that is its shape, not a damaged
      * count.
      */
    private def checkedKvHeads(layer: Int, width: Int): Int =
      checkedWidth(heads, width, s"${arch.id}.attention.head_count")
      val count = kvHeads(layer)
      checkedWidth(count, width, s"${arch.id}.attention.head_count_kv")
      require(count > 0, s"${arch.id}.attention.head_count_kv is $count on layer $layer, where a layer of attention needs at least one key/value head")
      require(heads % count == 0, s"${arch.id}.attention.head_count_kv is $count on layer $layer, which does not divide the model's $heads query heads")
      count

    private val swaHeadDim = optional[Int]("attention.key_length_swa").getOrElse(headDim)
    private val ropeBase = if arch.denseFirst then
      val base = required[Float]("rope.freq_base")
      require(base.isFinite && base > 0f, s"${arch.id}.rope.freq_base is $base, where it must be finite and positive")
      base
    else optional[Float]("rope.freq_base").getOrElse(DefaultRopeBase)
    private val window = flint.map(_.window).orElse(optional[Int]("attention.sliding_window").filter(_ > 0))
    private lazy val windowSize =
      if causal || arch == GemmaEmbedding2 then window.getOrElse(throw IllegalArgumentException("windowed layers without a window size"))
      else Unlimited
    private lazy val windowBase = optional[Float]("rope.freq_base_swa").getOrElse(if arch == Gemma3 then DefaultRopeBase else ropeBase)

    private def windowFlags(pattern: Option[IArray[Int]]): Int => Boolean = pattern match
      case Some(flags) => l => flags(l) != 0
      case None if window.isEmpty => _ => false
      case None => arch match
        case Gemma3      => _ % 6 < 5
        case MuseGlimmer => _ % 4 < 3
        case Gemma2      => _ % 2 == 0
        case _           => _ => false

    /** Which layers see only a window. In Gemma 3, a scalar pattern is the period between
      * global layers, as llama.cpp reads it, and an array has one flag per layer. A file that
      * gives neither keeps five windowed layers, then a global one. Gemma 2's files name only
      * the window. Its layers alternate, and the first one is windowed (llama.cpp reads the
      * family so, and the publisher's code says `not bool(layer % 2)`).
      */
    private val windowed: Int => Boolean =
      val key = "attention.sliding_window_pattern"
      flint match
        case Some(f) => l => f.windowPattern(l)
        case None if arch == GptOss => GptOssConfig.windowed(layers, optional[Int](key), optional[IArray[Int]](key))
        case None if arch == Gemma3 => optional[Int](key) match
          case Some(period) =>
            require(period >= 0, "negative sliding window period")
            l => period == 0 || l % period < period - 1
          case None => windowFlags(listed(key))
        case None => windowFlags(perLayer(key))

    // The width that sets the attention scale where the file names none. It is the global
    // width, or the windowed width where every attention layer sees a window and the unused
    // global width may be zero.
    private val scaledHeadDim =
      if (0 until layers).exists(l => !recurrent(l) && !windowed(l)) then headDim else swaHeadDim
    // Scales the global layers' positions linearly where a file asks for it, by a factor.
    // Scaling is linear unless the file names another kind (llama.cpp reads it so). A file
    // that names an unknown kind with a factor other than one is refused.
    private val scaling = optional[String]("rope.scaling.type").getOrElse("linear")
    private val yarn = Yarn.fromGguf(g, arch, headDim, windows = (0 until layers).exists(windowed))
    private val globalScale =
      val factor = optional[Float]("rope.scaling.factor")
      require(yarn.isDefined || Set("linear", "none")(scaling) || factor.forall(_ == 1f), s"position scaling of type $scaling is not supported")
      factor.filter(_ => scaling == "linear").fold(1f)(1f / _)

    // In Qwen3.5 and in Phi 4 Mini, only the front of a head vector rotates.
    private val rotated = if arch == Bert then Some(0) else optional[Int]("rope.dimension_count").filter(count => arch.turnsFront && count < headDim)
    // Flint switches rotation per layer by its own pattern. Muse Glimmer derives rotation
    // from the window pattern: a full layer rotates nothing (NoPE).
    private def layerRotated(l: Int): Option[Int] =
      if flint.exists(!_.ropePattern(l)) || (arch.turnsWindowedOnly && !windowed(l)) then Some(0)
      else rotated

    // The last layers of the small Gemma 4 models cache no keys and values. Each one attends
    // to the keys and values of the last layer before it that has its own and is of the same
    // kind, windowed or not.
    private val own = layers - optional[Int]("attention.shared_kv_layers").getOrElse(0)
    require(own == layers || (own >= 2 && own < layers && !windowed(own - 1) && windowed(own - 2)), "layers that share keys and values in an order that is not known")
    private def borrowed(l: Int) = Option.when(l >= own)(if windowed(l) then own - 2 else own - 1)

    private def shape(l: Int): AttentionShape =
      // A layer of linear attention caches no keys and values, so a zero count is its shape.
      if recurrent(l) then AttentionShape(headDim, 0, Unlimited, ropeBase, ropeFactors = false)
      else if windowed(l) then
        require(swaHeadDim > 0, s"${arch.id}.attention.key_length_swa is $swaHeadDim, where a windowed layer needs a positive head width")
        val kv = checkedKvHeads(l, swaHeadDim)
        AttentionShape(headDim = swaHeadDim, kvHeads = kv, window = windowSize, ropeBase = windowBase,
          ropeFactors = false, rotated = layerRotated(l), borrowed = borrowed(l))
      else
        require(headDim > 0, s"${arch.id}.attention.key_length is $headDim, where a full-attention layer needs a positive head width")
        val kv = checkedKvHeads(l, headDim)
        AttentionShape(headDim, kvHeads = kv, window = Unlimited, ropeBase,
          ropeFactors = true, ropeScale = globalScale, rotated = layerRotated(l), borrowed = borrowed(l))

    private val attention =
      val layered = IArray.tabulate(layers)(shape)
      for (target, layer) <- layered.iterator.zipWithIndex; from <- target.borrowed do
        require(from < layer && !recurrent(from) && layered(from).kvHeads == target.kvHeads && layered(from).headDim == target.headDim,
          s"layer $layer cannot borrow keys and values of a different geometry from layer $from")
      // Every call of a looped layer looks the same to the engine: full attention over the keys
      // and values of its own pass, however many passes the loop makes of it. The window of
      // each call belongs to its layer, which `Inkling2Config` says.
      if looped then
        // The widest layer, read once: every call is given the same shape.
        val widest = kvHeads.max
        IArray.fill(slots)(AttentionShape(headDim, widest, Unlimited, ropeBase, ropeFactors = false))
      else layered

    private def decisionNumbers(group: String): Map[String, Float] =
      val prefix = s"${arch.id}.decision.$group."
      g.metadata.iterator.collect { case (key, raw) if key.startsWith(prefix) =>
        val value = MetaReader.float.read.lift(raw).getOrElse(throw IllegalArgumentException(s"$key must be a real number"))
        require(value.isFinite && (group != "temperature" || value > 0), s"invalid $key of $value")
        key.drop(prefix.length) -> value
      }.toMap

    private val decision = optional[String]("decision.type").map { name =>
      val kind = DecisionKind.parse(name).getOrElse(throw IllegalArgumentException(s"this is a decision model with a head of a kind this engine does not know ('$name'), and it cannot answer without it: the engine knows ${DecisionKind.values.map(_.id).mkString(", ")}."))
      val biases = decisionNumbers("score_bias").map { (name, bias) =>
        name.split("\\.", -1).map(_.toIntOption) match
          case Array(Some(levels), Some(level)) if level >= 0 && level < levels => (levels, level) -> bias
          case _ => throw IllegalArgumentException(s"invalid decision.score_bias.$name: expected a level count and zero-based level")
      }
      DecisionHead(kind, decisionNumbers("temperature"), biases)
    }

    // An embedding model's output layer projects its states to the width the file names. If
    // that name is missing, the engine would hand back states of its own width instead.
    private val projected = optional[Int]("embedding_length_out")
    require(!arch.textEncoder || projected.forall(_ == dim),
      s"${arch.id}.embedding_length_out must match embedding_length ($dim) for this text encoder")
    require(arch != GemmaEmbedding2 || projected.isDefined, "gemma-embedding2 has no embedding_length_out: the width its states are projected to is not known")
    // The decision head slices the table of kind embeddings as F32 rows of the model's width.
    private val headLayers = optional[Int]("decision.block_count").filter(_ => arch == Lfm2).getOrElse(0)
    if headLayers > 0 then for table <- g.tensorOpt("token_types.weight") do
      require(table.tpe == GgmlType.F32 && table.cols == dim,
        s"${table.name} holds ${table.cols} columns of ${table.tpe}, where the decision head reads $dim columns of F32")

    private val qwen4 = Option.when(arch == Qwen4)(Qwen4Config(g, layers, recurrent))
    private val experts = routed.orElse(optional[Int]("expert_count").filter(_ > 0).map { count =>
      val widthKey = if arch == Llama && !g.metadata.contains("llama.expert_feed_forward_length") then "feed_forward_length" else "expert_feed_forward_length"
      ExpertShape(count, widest("expert_used_count"), widest(widthKey))
    })
    // Qwen4's shared expert is part of its streams (`StreamWeights`).
    private val sharedExpertWidth = flint.map(_.sharedWidth)
      .orElse(optional[Int]("expert_shared_feed_forward_length").filter(_ > 0 && arch != Qwen4))

    /** The widest dense block, where the layers' blocks differ. A file whose layers all have
      * experts may leave the width out or give 0. The shared expert is then the widest.
      */
    private def feedForward: Int = (arch, experts) match
      // A looped model has one width for every expert of every layer.
      case (Inkling2Loop | Qwen4, Some(shape)) => shape.hidden
      case (Inkling2Loop, None)                => widest("expert_feed_forward_length")
      case (Flint, _) =>
        val widths = perLayer("feed_forward_length").getOrElse(throw IllegalArgumentException(s"${arch.id}.feed_forward_length is missing"))
        require(widths.forall(_ > 0), s"${arch.id}.feed_forward_length is ${widths.mkString(", ")}, where it must be positive")
        widths.max
      case _ =>
        (perLayer("feed_forward_length").map(_.max) ++ sharedExpertWidth).maxOption
          .getOrElse(throw IllegalArgumentException("the file does not say how wide the feed-forward blocks are"))

    private val normEps = if arch.denseFirst then
      val eps = required[Float]("attention.layer_norm_rms_epsilon")
      require(eps.isFinite && eps >= 0f, s"${arch.id}.attention.layer_norm_rms_epsilon is $eps, where it must be finite and nonnegative")
      eps
    else optional[Float]("attention.layer_norm_rms_epsilon").getOrElse(1e-6f)
    private val trainedContext = required[Int]("context_length")
    require(!arch.denseFirst || trainedContext > 0, s"${arch.id}.context_length is $trainedContext, where it must be positive")
    // Granite's key is a divisor of its logits; Muse Glimmer's multiplies them.
    private val logitScale = scale("logit_scale").map { value =>
      require(value.isFinite && value > 0f, s"${arch.id}.logit_scale is $value, where it must be finite and positive")
      if arch.multipliesLogits then value else 1f / value
    }.getOrElse(1f)

    private def longRope: Option[LongRope] =
      Option.when(arch == Phi3 && Seq(LongRope.Short, LongRope.Long).exists(g.tensors.contains)) {
        require(g.tensors.contains(LongRope.Short) && g.tensors.contains(LongRope.Long), "Phi LongRoPE requires both short and long factor tensors")
        LongRope(required[Int]("rope.scaling.original_context_length"), trainedContext, optional[Float]("rope.scaling.attn_factor"))
      }

    private def attentionScale: Float = arch match
      case Gemma4 | GemmaEmbedding2 => 1f
      // The largest Gemma 3 (62 layers) scales by its width per head, not by its head size.
      case Gemma3 if layers == 62 => (1.0 / Math.sqrt(dim / heads)).toFloat
      // The largest Gemma 2 (46 layers) does the same: a twelfth where its heads of 128
      // would give 0.0884. No file of the family names the scale. The size is therefore
      // known by its depth.
      case Gemma2 if layers == 46 => (1.0 / Math.sqrt(dim / heads)).toFloat
      case _                      => scale("attention.scale").getOrElse(if scaledHeadDim > 0 then (1.0 / Math.sqrt(scaledHeadDim)).toFloat else 1f)

    def config: ModelConfig = ModelConfig(
      architecture = arch,
      dim = dim,
      ffnDim = lfm2.fold(feedForward)(_.denseWidth),
      heads = heads,
      attention = attention,
      yarn = yarn,
      longRope = longRope,
      // A looped model pads its vocabulary; only the unpadded count names tokens.
      vocabSize = if looped then required[Int]("vocab_size_unpadded") else g.tensor("token_embd.weight").rows,
      trainedContext = trainedContext,
      normEps = normEps,
      attentionScale = attentionScale,
      embeddingScale = if arch.scalesEmbeddings then Math.sqrt(dim).toFloat else scale("embedding_scale").getOrElse(1f),
      residualScale = residualScale,
      logitScale = logitScale,
      logitSoftCap = scale("final_logit_softcapping"),
      attentionSoftCap = scale("attn_logit_softcapping"),
      pooling = optional[Int]("pooling_type").flatMap(Pooling.parse),
      experts = experts,
      delta = delta,
      // A looped model's convolutions are its own (`Loop`), four to a call.
      conv = conv.filterNot(_ => looped),
      recurrent = recurrent,
      projected = projected,
      decision = decision,
      causal = causal,
      // In Qwen4 the key is the width of a row of the n-gram table.
      perLayerInput = optional[Int]("embedding_length_per_layer_input").filter(_ > 0 && arch != Qwen4),
      streams = qwen4.map(_.streams),
      indexer = qwen4.map(_.indexer),
      ngrams = qwen4.flatMap(_.ngrams),
      headLayers = headLayers,
      layerNormEps = optional[Float]("attention.layer_norm_epsilon").getOrElse(DefaultLayerNormEps),
      wholeLimit = Option.unless(causal || arch == GemmaEmbedding2)(window.fold(Int.MaxValue)(_ / 2)),
      ropeAxes = optional[IArray[Int]]("rope.dimension_sections").filter(_.length >= 3).map(interleavedAxes(headDim, _)),
      deepstack = optional[Int]("n_deepstack_layers").getOrElse(0),
      leadingDense = flint.map(_.leadingDense).orElse(lfm2.map(_.leadingDense)).getOrElse(0),
      sharedExpertWidth = sharedExpertWidth,
      expertRouting = flint.map(_.routing).orElse(lfm2.map(_.routing))
        .orElse(looping.map(c => ExpertRouting(ExpertGating.Sigmoid, scale = if c.expertWeightsScale == 0f then 1f else c.expertWeightsScale))).getOrElse(ExpertRouting()),
      embeddingNorm = arch.normalizesEmbeddings,
      postNormEps = arch.postNormEps,
      looping = looping,
      attentionTemperature = if arch == Mistral3 then Mistral3Config.queryTemperature(g, yarn, causal) else None,
    )
