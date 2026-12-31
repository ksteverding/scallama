package scallama.model.latent

import scallama.backend.{ExpertGating, KvPages}
import scallama.gguf.GgufFile
import scallama.model.AttentionShape

/** One cache row holds the latent vector and the rotated key shared by all heads.
  * Each head scores an expanded key with its own content and the same rotated tail.
  */
private[model] final case class GlmConfig(
    dim: Int,
    layers: Int,
    context: Int,
    vocab: Int,
    heads: Int,
    queryRank: Int,
    rank: Int,
    plain: Int,
    rotary: Int,
    value: Int,
    dense: Int,
    expertWidth: Int,
    experts: Int,
    used: Int,
    eps: Float,
    theta: Float,
    scale: Float,
):
  val rowWidth: Int = rank + rotary
  val keyWidth: Int = plain + rotary
  private[latent] lazy val frequencies: Array[Double] =
    Array.tabulate(rotary / 2)(i => Math.pow(theta.toDouble, -2.0 * i / rotary))

private[model] object GlmConfig:
  private val prefix = "deepseek2."

  // Other deepseek2 models use different RoPE scaling and routing. Refuse any
  // parameter that the GLM decoder cannot account for.
  private val parameters = Set(
    "block_count", "context_length", "embedding_length", "vocab_size", "nextn_predict_layers",
    "attention.head_count", "attention.head_count_kv", "attention.q_lora_rank", "attention.kv_lora_rank",
    "attention.key_length", "attention.value_length", "attention.key_length_mla", "attention.value_length_mla",
    "attention.layer_norm_rms_epsilon", "attention.causal", "rope.dimension_count", "rope.freq_base",
    "feed_forward_length", "leading_dense_block_count", "expert_feed_forward_length",
    "expert_count", "expert_used_count", "expert_shared_count", "expert_group_count", "expert_group_used_count",
    "expert_gating_func", "expert_weights_norm", "expert_weights_scale",
  )

  private def checkGraph(file: GgufFile): Unit =
    def expect(name: String, expected: Int): Unit =
      val n = file[Int](prefix + name)
      require(n == expected, s"$prefix$name is $n, expected $expected")

    require(file[String]("general.architecture") == "deepseek2", "GLM requires general.architecture deepseek2")
    if file.metadata.contains("general.type") then
      require(file[String]("general.type") == "model", "GLM requires general.type model")
    for key <- file.metadata.keysIterator do
      require(!key.startsWith("prism.hadamard.") && (!key.startsWith(prefix) || parameters(key.stripPrefix(prefix))),
        s"unsupported GLM parameter $key")
    if file.metadata.contains(prefix + "nextn_predict_layers") then expect("nextn_predict_layers", 0)
    if file.metadata.contains(prefix + "attention.causal") then
      require(file[Boolean](prefix + "attention.causal"), "deepseek2.attention.causal must be true")
    expect("attention.head_count_kv", 1)
    expect("leading_dense_block_count", 1)
    expect("expert_shared_count", 1)
    expect("expert_group_count", 1)
    expect("expert_group_used_count", 1)
    expect("expert_gating_func", ExpertGating.Sigmoid.code)
    require(file[Boolean](prefix + "expert_weights_norm"), "deepseek2.expert_weights_norm must be true")

  def fromGguf(file: GgufFile): GlmConfig =
    checkGraph(file)
    def positive(name: String): Int =
      val n = file[Int](prefix + name)
      require(n > 0, s"$prefix$name must be positive, got $n")
      n
    def positiveFloat(name: String): Float =
      val n = file[Float](prefix + name)
      require(n.isFinite && n > 0f, s"$prefix$name must be finite and positive, got $n")
      n

    val rank = positive("attention.kv_lora_rank")
    val rotary = positive("rope.dimension_count")
    val key = positive("attention.key_length_mla")
    require(rotary % 2 == 0, "deepseek2.rope.dimension_count must be even")
    require(key > rotary, "deepseek2.attention.key_length_mla must exceed rope.dimension_count")
    require(positive("attention.key_length").toLong == rank.toLong + rotary,
      "deepseek2.attention.key_length must equal attention.kv_lora_rank plus rope.dimension_count")
    require(positive("attention.value_length") == rank,
      "deepseek2.attention.value_length must equal attention.kv_lora_rank")

    val config = GlmConfig(
      dim = positive("embedding_length"),
      layers = positive("block_count"),
      context = positive("context_length"),
      vocab = positive("vocab_size"),
      heads = positive("attention.head_count"),
      queryRank = positive("attention.q_lora_rank"),
      rank = rank,
      plain = key - rotary,
      rotary = rotary,
      value = positive("attention.value_length_mla"),
      dense = positive("feed_forward_length"),
      expertWidth = positive("expert_feed_forward_length"),
      experts = positive("expert_count"),
      used = positive("expert_used_count"),
      eps = positiveFloat("attention.layer_norm_rms_epsilon"),
      theta = positiveFloat("rope.freq_base"),
      scale = positiveFloat("expert_weights_scale"),
    )
    checkSizes(file, config)
    config

  private def checkSizes(file: GgufFile, c: GlmConfig): Unit =
    require(c.layers > 1, "deepseek2.block_count must include a dense block and a routed block")
    // The router scores a group by its best two experts, even with one group.
    require(c.experts >= 2, "deepseek2.expert_count must be at least two")
    require(c.used <= c.experts, s"deepseek2.expert_used_count is ${c.used} for expert_count ${c.experts}")
    if file.metadata.contains("tokenizer.ggml.tokens") then
      require(file[IArray[String]]("tokenizer.ggml.tokens").length == c.vocab,
        s"deepseek2.vocab_size ${c.vocab} disagrees with tokenizer.ggml.tokens")
    AttentionShape.checkedWidth(c.heads, c.keyWidth, prefix + "attention.head_count with attention.key_length_mla"): Unit
    AttentionShape.checkedWidth(c.heads, c.value, prefix + "attention.head_count with attention.value_length_mla"): Unit
    require(c.layers.toLong * c.rowWidth <= Int.MaxValue / KvPages.BlockSize,
      "deepseek2.block_count and attention.key_length give a cache page too large for one array")
    require(c.dim.toLong * c.expertWidth <= Int.MaxValue,
      "deepseek2.embedding_length and expert_feed_forward_length give an expert matrix too large for one array")
