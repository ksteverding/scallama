package scallama.model

import scallama.Sizes
import scallama.gguf.{GgmlType, GgufFile}

/** The DFlash2 draft paired with Muse Glimmer. Its inputs include the outputs of the
  * zero-based target layers in `taps`, concatenated in that order.
  */
private[scallama] final case class DFlashConfig(
    dim: Int,
    hidden: Int,
    layers: Int,
    blockSize: Int,
    context: Int,
    heads: Int,
    kvHeads: Int,
    headDim: Int,
    window: Int,
    theta: Float,
    eps: Float,
    taps: Vector[Int],
    groupSize: Int,
    rank: Int,
    topK: Int,
    vocab: Int,
    mask: Int,
):
  require(blockSize >= 2 && blockSize <= context,
    s"dflash.block_size of $blockSize must fit the pending token and at least one proposal within $context positions")
  require(window >= blockSize && window < ModelConfig.Unlimited,
    s"dflash.attention.sliding_window of $window must be finite and cover dflash.block_size of $blockSize tokens")
  require(heads % kvHeads == 0, s"dflash.attention.head_count_kv of $kvHeads must divide the $heads query heads")
  require(headDim % 2 == 0, s"dflash.attention.key_length of $headDim must be even for rotary pairs")
  require(dim % groupSize == 0, s"dflash.conv_group_size of $groupSize must divide the embedding width of $dim")
  require(topK <= vocab, s"dflash.selector_top_k of $topK exceeds the vocabulary of $vocab tokens")
  require(mask >= 0 && mask < vocab, s"tokenizer.ggml.mask_token_id of $mask is outside the vocabulary of $vocab tokens")

  val qDim: Int  = AttentionShape.checkedWidth(heads, headDim, "dflash.attention.head_count")
  val kvDim: Int = AttentionShape.checkedWidth(kvHeads, headDim, "dflash.attention.head_count_kv")
  val featureDim: Int = Sizes.product(taps.size, dim)("dflash.target_layers gives too many values for one feature row")
  // Each group has two coefficients before the sub-block and two after it.
  val convDim: Int = Sizes.product(4, dim / groupSize)("dflash.conv_group_size gives too many convolution coefficients")

  // A block has one pending token. Only the remaining rows go through the selector.
  private def checkRows(rows: Int, width: Int, key: String): Unit =
    require(rows.toLong * width <= Int.MaxValue, s"dflash.block_size and dflash.$key give too many values for one buffer")
  checkRows(blockSize, featureDim, "target_layers")
  checkRows(blockSize, qDim, "attention.head_count")
  checkRows(blockSize, hidden, "feed_forward_length")
  checkRows(blockSize, Sizes.product(4, dim)("dflash.embedding_length gives too many convolution weights"), "embedding_length")
  checkRows(blockSize - 1, rank, "selector_rank")
  checkRows(blockSize - 1, vocab, "vocab_size")
  require((window.toLong + blockSize) * kvDim <= Int.MaxValue,
    "dflash.attention.sliding_window and dflash.block_size give too many values for one key or value buffer")

private[scallama] object DFlashConfig:
  // Other drafts with this architecture name use different target states, masks or heads.
  private val parameters = Set(
    "block_count", "block_size", "context_length", "embedding_length", "feed_forward_length", "target_layers",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.causal", "attention.sliding_window", "attention.sliding_window_pattern", "attention.layer_norm_rms_epsilon",
    "rope.freq_base", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k",
    "sample_from_anchor", "has_markov_context", "has_confidence_head", "rope.dimension_count", "vocab_size",
  )

  def from(file: GgufFile, target: GgufFile, config: ModelConfig): DFlashConfig =
    require(file[String]("general.architecture") == Architecture.Dflash.id, "expected a dflash draft")
    require(target[String]("general.architecture") == Architecture.MuseGlimmer.id && config.architecture == Architecture.MuseGlimmer &&
      config.causal && config.decision.isEmpty && config.pooling.isEmpty, "DFlash2 requires a causal Muse Glimmer target")
    def positive(name: String): Int =
      val value = file[Int](s"dflash.$name")
      require(value > 0, s"dflash.$name must be positive, got $value")
      value
    def real(name: String): Float =
      val value = file[Float](s"dflash.$name")
      require(value.isFinite && value > 0f, s"dflash.$name must be positive and finite, got $value")
      value

    val layers = positive("block_count")
    val dim = positive("embedding_length")
    val context = positive("context_length")
    val headDim = positive("attention.key_length")
    require(dim == config.dim, s"dflash.embedding_length of $dim differs from the target width of ${config.dim}")
    require(context == config.trainedContext, s"dflash.context_length of $context differs from the target context of ${config.trainedContext}")
    checkProfile(file, layers, headDim, config.vocabSize)
    val mask = file[Int]("tokenizer.ggml.mask_token_id")
    checkVocabulary(file, target, config, mask)
    DFlashConfig(
      dim = dim, hidden = positive("feed_forward_length"), layers = layers, blockSize = positive("block_size"), context = context,
      heads = positive("attention.head_count"), kvHeads = positive("attention.head_count_kv"), headDim = headDim,
      window = positive("attention.sliding_window"), theta = real("rope.freq_base"), eps = real("attention.layer_norm_rms_epsilon"),
      taps = outputs(file, config.layers), groupSize = positive("conv_group_size"), rank = positive("selector_rank"),
      topK = positive("selector_top_k"), vocab = config.vocabSize, mask = mask,
    )

  private def checkProfile(file: GgufFile, layers: Int, headDim: Int, vocab: Int): Unit =
    for key <- file.metadata.keysIterator do
      require(!key.startsWith("prism.hadamard.") && (!key.startsWith("dflash.") || parameters(key.stripPrefix("dflash."))),
        s"unsupported DFlash2 parameter $key")
    for key <- Seq("dflash.sample_from_anchor", "dflash.has_markov_context", "dflash.has_confidence_head") do
      require(!file.metadata.contains(key) || !file[Boolean](key), s"Muse Glimmer DFlash2 requires $key to be false")
    require(!file[Boolean]("dflash.attention.causal"), "Muse Glimmer DFlash2 requires dflash.attention.causal to be false")
    val pattern = file[IArray[Int]]("dflash.attention.sliding_window_pattern")
    require(pattern.length == layers && pattern.forall(_ == 1),
      s"dflash.attention.sliding_window_pattern must enable the window for all $layers draft layers")
    require(file[Int]("dflash.attention.value_length") == headDim, s"dflash.attention.value_length must equal the key width of $headDim")
    require(!file.metadata.contains("dflash.rope.dimension_count") || file[Int]("dflash.rope.dimension_count") == headDim,
      s"dflash.rope.dimension_count must equal the head width of $headDim")
    require(!file.metadata.contains("dflash.vocab_size") || file[Int]("dflash.vocab_size") == vocab,
      s"dflash.vocab_size must match the target vocabulary of $vocab tokens")
    require(file[Int]("dflash.conv_kernel_size") == 2, "Muse Glimmer DFlash2 requires dflash.conv_kernel_size of 2")

  private def outputs(file: GgufFile, layers: Int): Vector[Int] =
    val inputs = file[IArray[Int]]("dflash.target_layers")
    require(inputs.nonEmpty && inputs.forall(i => i > 0 && i <= layers),
      s"dflash.target_layers must name one or more layer inputs in the range 1 to $layers")
    require(inputs.indices.drop(1).forall(i => inputs(i) > inputs(i - 1)),
      "dflash.target_layers must be in strictly increasing order")
    // GGUF names the input to the following layer. LayerPass reports the completed layer.
    inputs.iterator.map(_ - 1).toVector

  private def checkVocabulary(file: GgufFile, target: GgufFile, config: ModelConfig, mask: Int): Unit =
    // Only the target splits text. The two files can name different pre-tokenizers.
    val model = "tokenizer.ggml.model"
    require(file[String](model) == "gpt2" && target[String](model) == "gpt2", s"Muse Glimmer DFlash2 requires $model gpt2")
    val tokens = target[IArray[String]]("tokenizer.ggml.tokens")
    require(tokens.length == config.vocabSize && tokens.sameElements(file[IArray[String]]("tokenizer.ggml.tokens")),
      "DFlash2 and target token IDs differ in tokenizer.ggml.tokens")
    for kind <- Seq("bos", "eos", "eot", "padding") do
      val key = s"tokenizer.ggml.${kind}_token_id"
      if target.metadata.contains(key) && file.metadata.contains(key) then
        require(target[Int](key) == file[Int](key), s"DFlash2 and target $key differ")
    val maskKey = "tokenizer.ggml.mask_token_id"
    require(!target.metadata.contains(maskKey) || target[Int](maskKey) == mask, s"DFlash2 and target $maskKey differ")
    for name <- Seq("token_embd.weight", "output.weight") do
      val table = target.tensorOpt(name).getOrElse(throw IllegalArgumentException(s"missing DFlash2 target table '$name'"))
      require(table.shape.sameElements(Seq(config.vocabSize, config.dim)),
        s"target $table must have shape ${config.vocabSize}×${config.dim}")
      require(table.elems <= Int.MaxValue, s"target $name has too many elements for a DFlash2 weight")
      require(table.tpe == GgmlType.Q4_K || table.tpe == GgmlType.F32, s"unsupported target $table for Muse Glimmer DFlash2")
