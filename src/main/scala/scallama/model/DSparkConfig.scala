package scallama.model

import scallama.Sizes
import scallama.gguf.GgufFile

/** Inkling 2 Mini's DSpark draft with a recurrent Markov head.
  *
  * `taps` lists zero-based target visits in file order. Entries below the target's visit
  * count tap the residual stream entering that visit; the final entry equals the visit count
  * and taps the state after the target's output normalization.
  */
private[scallama] final case class DSparkConfig(
    dim: Int,
    hidden: Int,
    layers: Int,
    blockSize: Int,
    context: Int,
    heads: Int,
    kvHeads: Int,
    headDim: Int,
    window: Int,
    windowed: Vector[Boolean],
    theta: Float,
    eps: Float,
    taps: Vector[Int],
    rank: Int,
    softCap: Float,
    vocab: Int,
):
  /** Context positions visible before the block anchor in a windowed draft layer. */
  val preceding: Int = window - 1

  require(blockSize >= 2 && blockSize <= CheckStates.Rows && blockSize <= context,
    s"dflash.block_size of $blockSize must fit the anchor and 1 to ${CheckStates.Rows - 1} proposals within $context positions")
  require(window >= blockSize && window < ModelConfig.Unlimited && window.toLong + blockSize <= Int.MaxValue / 2,
    s"dflash.attention.sliding_window of $window must be finite and cover dflash.block_size of $blockSize tokens")
  require(windowed.length == layers, s"dflash.attention.sliding_window_pattern must have $layers entries")
  require(heads % kvHeads == 0, s"dflash.attention.head_count_kv of $kvHeads must divide the $heads query heads")
  require(headDim % 2 == 0, s"dflash.attention.key_length of $headDim must be even for rotary pairs")
  require(rank > 0, s"DSpark markov rank must be positive, got $rank")
  require(softCap.isFinite && softCap > 0f, s"dflash.final_logit_softcapping must be positive and finite, got $softCap")
  require(taps.size >= 2, "dflash.target_layers must name at least two target visits")

  val qDim: Int     = AttentionShape.checkedWidth(heads, headDim, "dflash.attention.head_count")
  val kvDim: Int    = AttentionShape.checkedWidth(kvHeads, headDim, "dflash.attention.head_count_kv")
  val jointIn: Int  = checkedSum(Sizes.product(2, rank)("DSpark markov rank overflows joint_proj input"),
    Sizes.product(2, dim)("dflash.embedding_length overflows joint_proj input"))
  val jointOut: Int = Sizes.product(3, rank)("DSpark markov rank overflows joint_proj output")

  private def checkedSum(a: Int, b: Int): Int =
    try Math.addExact(a, b)
    catch case _: ArithmeticException => throw IllegalArgumentException("DSpark joint_proj width overflows Int")

  private def checkRows(rows: Int, width: Int, key: String): Unit =
    require(rows.toLong * width <= Int.MaxValue, s"dflash.block_size and dflash.$key give too many values for one buffer")
  checkRows(blockSize, dim, "embedding_length")
  checkRows(blockSize, qDim, "attention.head_count")
  checkRows(blockSize, kvDim, "attention.head_count_kv")
  checkRows(blockSize, hidden, "feed_forward_length")
  checkRows(blockSize - 1, vocab, "vocab_size")
  require((preceding.toLong + blockSize) * kvDim <= Int.MaxValue,
    "dflash.attention.sliding_window and dflash.block_size give too many values for one key or value buffer")

private[scallama] object DSparkConfig:
  // Other drafts with this architecture name use different target states, convolutions or heads.
  private val parameters = Set(
    "block_count", "block_size", "context_length", "embedding_length", "feed_forward_length", "target_layers",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.causal", "attention.sliding_window", "attention.sliding_window_pattern", "attention.layer_norm_rms_epsilon",
    "rope.dimension_count", "rope.freq_base", "sample_from_anchor", "has_markov_context", "has_confidence_head",
    "final_logit_softcapping", "vocab_size",
  )

  def from(file: GgufFile, target: GgufFile, config: ModelConfig): DSparkConfig =
    require(file[String]("general.architecture") == Architecture.Dflash.id, "expected a dflash draft")
    require(target[String]("general.architecture") == Architecture.Inkling2Loop.id && config.architecture == Architecture.Inkling2Loop &&
      config.looping.isDefined && config.causal && config.decision.isEmpty && config.pooling.isEmpty,
      "Inkling 2 DSpark requires a causal looped Inkling 2 target")

    def positive(name: String): Int =
      val value = file[Int](s"dflash.$name")
      require(value > 0, s"dflash.$name must be positive, got $value")
      value
    def real(name: String): Float =
      val value = file[Float](s"dflash.$name")
      require(value.isFinite && value > 0f, s"dflash.$name must be positive and finite, got $value")
      value

    val layers  = positive("block_count")
    val dim     = positive("embedding_length")
    val context = positive("context_length")
    val headDim = positive("attention.key_length")
    require(dim == config.dim, s"dflash.embedding_length of $dim differs from the target width of ${config.dim}")
    require(context == config.trainedContext, s"dflash.context_length of $context differs from the target context of ${config.trainedContext}")
    val (windowed, softCap) = checkProfile(file, layers, headDim, config)
    val taps = visits(file, config.layers)
    checkVocabulary(file, target, config)
    val w1 = file.tensorOpt("markov_w1.weight").getOrElse(throw IllegalArgumentException("missing DSpark tensor 'markov_w1.weight'"))
    require(w1.shape.length == 2 && w1.rows == config.vocabSize && w1.cols > 0,
      s"unexpected $w1, expected [${config.vocabSize}×rank]")

    DSparkConfig(
      dim = dim, hidden = positive("feed_forward_length"), layers = layers, blockSize = positive("block_size"),
      context = context, heads = positive("attention.head_count"), kvHeads = positive("attention.head_count_kv"),
      headDim = headDim, window = positive("attention.sliding_window"), windowed = windowed,
      theta = real("rope.freq_base"), eps = real("attention.layer_norm_rms_epsilon"),
      taps = taps, rank = w1.cols, softCap = softCap, vocab = config.vocabSize,
    )

  private def checkProfile(file: GgufFile, layers: Int, headDim: Int, config: ModelConfig): (Vector[Boolean], Float) =
    for key <- file.metadata.keysIterator do
      require(!key.startsWith("prism.hadamard.") && (!key.startsWith("dflash.") || parameters(key.stripPrefix("dflash."))),
        s"unsupported Inkling 2 DSpark parameter $key")
    require(!file[Boolean]("dflash.sample_from_anchor"), "Inkling 2 DSpark requires dflash.sample_from_anchor to be false")
    require(file[Boolean]("dflash.has_markov_context"), "Inkling 2 DSpark requires dflash.has_markov_context to be true")
    require(!file.metadata.contains("dflash.has_confidence_head") || !file[Boolean]("dflash.has_confidence_head"),
      "Inkling 2 DSpark requires dflash.has_confidence_head to be false")
    require(!file.metadata.contains("dflash.attention.causal") || !file[Boolean]("dflash.attention.causal"),
      "Inkling 2 DSpark requires dflash.attention.causal to be false")
    val softCap = file[Float]("dflash.final_logit_softcapping")
    require(softCap.isFinite && softCap > 0f && config.logitSoftCap.contains(softCap),
      s"dflash.final_logit_softcapping of $softCap must match the target soft cap of ${config.logitSoftCap.getOrElse(0f)}")
    val pattern = file[IArray[Int]]("dflash.attention.sliding_window_pattern")
    require(pattern.length == layers && pattern.forall(v => v == 0 || v == 1),
      s"dflash.attention.sliding_window_pattern must specify a boolean for each of the $layers draft layers")
    require(file[Int]("dflash.attention.value_length") == headDim, s"dflash.attention.value_length must equal the key width of $headDim")
    require(!file.metadata.contains("dflash.rope.dimension_count") || file[Int]("dflash.rope.dimension_count") == headDim,
      s"dflash.rope.dimension_count must equal the head width of $headDim")
    require(!file.metadata.contains("dflash.vocab_size") || file[Int]("dflash.vocab_size") == config.vocabSize,
      s"dflash.vocab_size must match the target vocabulary of ${config.vocabSize} tokens")
    pattern.iterator.map(_ == 1).toVector -> softCap

  private def visits(file: GgufFile, targetVisits: Int): Vector[Int] =
    val ids = file[IArray[Int]]("dflash.target_layers")
    require(ids.length >= 2 && ids.forall(i => i >= 0 && i <= targetVisits),
      s"dflash.target_layers must name at least two visits in the range 0 to $targetVisits")
    require(ids.indices.drop(1).forall(i => ids(i) > ids(i - 1)),
      "dflash.target_layers must be in strictly increasing order")
    require(ids.last == targetVisits,
      s"dflash.target_layers must end at the output normalization visit $targetVisits")
    ids.toVector

  private def checkVocabulary(file: GgufFile, target: GgufFile, config: ModelConfig): Unit =
    val model = "tokenizer.ggml.model"
    require(file[String](model) == "gpt2" && target[String](model) == "gpt2", s"Inkling 2 DSpark requires $model gpt2")
    val tokens = target[IArray[String]]("tokenizer.ggml.tokens")
    require(tokens.length == config.vocabSize && tokens.sameElements(file[IArray[String]]("tokenizer.ggml.tokens")),
      "DSpark and target token IDs differ in tokenizer.ggml.tokens")
    for kind <- Seq("bos", "eos", "eot", "padding") do
      val key = s"tokenizer.ggml.${kind}_token_id"
      if target.metadata.contains(key) && file.metadata.contains(key) then
        require(target[Int](key) == file[Int](key), s"DSpark and target $key differ")
    for name <- Seq("token_embd.weight", "output.weight") do
      val table = target.tensorOpt(name).getOrElse(throw IllegalArgumentException(s"missing DSpark target table '$name'"))
      val unpadded = LoopWeights.firstRows(table, config.vocabSize)
      require(unpadded.shape.sameElements(Seq(config.vocabSize, config.dim)),
        s"target $table must have at least ${config.vocabSize} rows of ${config.dim}")
      require(unpadded.elems <= Int.MaxValue, s"target $name has too many elements for a DSpark weight")
    val outNorm = target.tensorOpt("output_norm.weight").getOrElse(throw IllegalArgumentException("missing DSpark target tensor 'output_norm.weight'"))
    require(outNorm.elems == config.dim, s"target $outNorm must have ${config.dim} elements")
