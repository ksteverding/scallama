package scallama.model

import scallama.Sizes
import scallama.backend.{DeltaShape, ExpertGating, ExpertRouting, RouterBiasSpace}
import scallama.gguf.{GgufFile, MetaReader, MetaValue}

/** Feed-forward widths by layer. A zero in both arrays leaves the layer with only its mixer.
  * Routed experts read and write rows of `latent` values. The shared expert works at the
  * model's full width.
  */
final case class NemoConfig(dense: IArray[Int], routed: IArray[Int], latent: Int):
  /** The card can rewrite a down matrix. It must read each up matrix as stored. */
  private[scallama] def checkCudaExperts(file: GgufFile): Unit =
    for l <- routed.indices if routed(l) > 0 do
      val up = file.tensor(s"blk.$l.ffn_up_exps.weight")
      require(DeviceNeeds.nativeFormats(up.tpe), s"No CUDA product for $up. Use --backend cpu.")

object NemoConfig:
  // Each hyper-connection reads, mixes and writes the three residual streams.
  private[scallama] inline val StreamCount = 3
  // Cap the group count before computing the recurrent widths. The cap is chosen, not measured.
  private inline val MaxGroups = 256

  private[model] def fromGguf(g: GgufFile): ModelConfig =
    val arch = Architecture.NemoChonk
    def key(name: String): String = s"${arch.id}.$name"
    def required[A: MetaReader](name: String): A = g[A](key(name))
    def optional[A: MetaReader](name: String): Option[A] = Option.when(g.metadata.contains(key(name)))(required[A](name))
    def positive(name: String): Int =
      val value = required[Int](name)
      require(value > 0, s"${key(name)} must be positive, got $value")
      value
    def expect(name: String, expected: Int): Unit =
      val value = required[Int](name)
      require(value == expected, s"${key(name)} is $value, expected $expected")
    // Compare the value before narrowing a GGUF double. Accept either representation of the
    // specified constant, including the exact value of the preview's float.
    def fixed(name: String, expected: Double, allowMissing: Boolean = false): Float =
      g.metadata.get(key(name)) match
        case Some(MetaValue.Real(value)) =>
          require(value == expected || value == expected.toFloat.toDouble, s"${key(name)} is $value, expected $expected")
          value.toFloat
        case None if allowMissing => expected.toFloat
        case _ => throw IllegalArgumentException(s"${key(name)} must be the real number $expected")

    require(!g.tensors.keysIterator.exists(_.startsWith("v.blk.")), "NemoChonk's image encoder is unsupported. Load the text GGUF alone.")
    require(!g.metadata.contains("general.type") || g[String]("general.type") == "model", "NemoChonk needs the text model GGUF")
    require(!g.metadata.contains("prism.hadamard.block_size"), "NemoChonk requires weights in their original basis")
    require(optional[Boolean]("attention.causal").forall(identity), "NemoChonk requires causal attention")
    // The preview fixes the squared ReLU limit at 16 and the denominator floor at 2^-14. The
    // file has no fields for these operations. A new model parameter needs a decoder that
    // understands it, whatever name the writer gives it.
    val parameters = Set(
      "nextn_predict_layers", "block_count", "embedding_length", "context_length", "vocab_size",
      "hyper_connection.count", "rope.freq_base", "feed_forward_length", "expert_feed_forward_length",
      "ssm.group_count", "ssm.time_step_rank", "ssm.state_size", "ssm.inner_size", "ssm.conv_kernel", "ssm.decay_min",
      "attention.causal", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
      "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k", "attention.scale",
      "attention.layer_norm_rms_epsilon", "attention.layer_norm_epsilon", "moe_latent_size", "expert_count",
      "expert_used_count", "expert_shared_count", "expert_gating_func", "expert_group_count",
      "expert_weights_scale", "expert_weights_norm", "router_bias_space",
    )
    val prefix = key("")
    for k <- g.metadata.keysIterator if k.startsWith(prefix) do
      require(parameters(k.stripPrefix(prefix)), s"unsupported NemoChonk parameter $k")

    // A published file can end with a prediction (MTP) block, which the decoder leaves alone.
    val blocks = positive("block_count")
    val predicted = optional[Int]("nextn_predict_layers").getOrElse(0)
    require(predicted >= 0 && predicted < blocks, s"${key("nextn_predict_layers")} is $predicted of $blocks blocks")
    val layers = blocks - predicted
    val ends = (layers until blocks).map(l => s"blk.$l.")
    for name <- g.tensors.keysIterator if name.contains(".nextn.") do
      require(ends.exists(name.startsWith), s"NemoChonk MTP tensor $name is outside the $predicted prediction blocks")
    val dim = positive("embedding_length")
    val context = positive("context_length")
    val vocab = g.tensor("token_embd.weight").rows
    require(optional[Int]("vocab_size").forall(_ == vocab), s"nemochonk.vocab_size differs from the $vocab token embeddings")
    def check(name: String, shape: Int*): Unit =
      val t = g.tensor(name)
      require(t.shape.sameElements(shape), s"unexpected shape of $t, expected ${shape.mkString("×")}")
    check("token_embd.weight", vocab, dim)
    check("output.weight", vocab, dim)
    check("output_norm.weight", dim)
    check("hc_head_read.weight", StreamCount)
    // Check the layer count against the directory before using it to size any array.
    for l <- 0 until layers do check(s"blk.$l.attn_norm.weight", dim)

    def perLayer(name: String): IArray[Int] =
      val values = g.get[Int](key(name)).fold(required[IArray[Int]](name))(n => IArray.fill(blocks)(n))
      require(values.length == blocks, s"${key(name)} has ${values.length} entries for $blocks blocks")
      values.take(layers)

    expect("hyper_connection.count", StreamCount)
    val groups = positive("ssm.group_count")
    require(groups <= MaxGroups, s"nemochonk.ssm.group_count is $groups, expected at most $MaxGroups")
    expect("ssm.time_step_rank", groups)
    // The file must describe the same key and value widths and convolution as the delta rule.
    val keyWidth = 128
    val valueWidth = 64
    val taps = 4
    expect("ssm.state_size", keyWidth)
    expect("ssm.inner_size", Sizes.elements(valueWidth, groups))
    expect("ssm.conv_kernel", taps)
    val minimum = g.metadata.get(key("ssm.decay_min")) match
      case Some(MetaValue.Real(value)) =>
        require(value == 0.0 || value == -20.0, s"${key("ssm.decay_min")} is $value, expected 0.0 or -20.0")
        value.toFloat
      case None => 0f
      case Some(other) => throw IllegalArgumentException(s"${key("ssm.decay_min")} is $other, expected 0.0 or -20.0")
    val delta = DeltaShape(groups, groups, keyWidth, taps, updates = 3, valueWidth = Some(valueWidth), decayMin = minimum)

    val heads = positive("attention.head_count")
    val width = positive("attention.key_length")
    expect("attention.value_length", width)
    AttentionShape.checkedWidth(heads, width, key("attention.head_count"))
    val kv = perLayer("attention.head_count_kv")
    require(kv.forall(n => n == 0 || n == 1), "nemochonk.attention.head_count_kv must be 0 for recurrence or 1 for attention")
    // The GGUF gives a frequency base even though no components rotate.
    val attention = kv.map(n => AttentionShape(width, n, ModelConfig.Unlimited, 10000f, ropeFactors = false, rotated = Some(0)))
    val indexer = IndexerShape(positive("attention.indexer.head_count"), positive("attention.indexer.key_length"),
      positive("attention.indexer.top_k"), block = 1)
    AttentionShape.checkedWidth(indexer.heads, indexer.headDim, key("attention.indexer.head_count"))

    val dense = perLayer("feed_forward_length")
    val routed = perLayer("expert_feed_forward_length")
    require(dense.forall(_ >= 0), "nemochonk.feed_forward_length has a negative width")
    require(routed.forall(_ >= 0), "nemochonk.expert_feed_forward_length has a negative width")
    require(dense.indices.forall(l => dense(l) == 0 || routed(l) == 0),
      "nemochonk.feed_forward_length and expert_feed_forward_length cannot both be positive in one layer")
    val latent = positive("moe_latent_size")
    val experts = ExpertShape(positive("expert_count"), positive("expert_used_count"), routed.max)
    for l <- 0 until layers do
      def present(name: String) = g.tensors.contains(s"blk.$l.$name.weight")
      require(present("ffn_norm") == (dense(l) > 0 || routed(l) > 0) &&
        present("ffn_up") == (dense(l) > 0) && present("ffn_up_exps") == (routed(l) > 0),
        s"blk.$l feed-forward tensors disagree with the configured widths")
      if routed(l) > 0 then
        def matrix(name: String, rows: Int, cols: Int): Unit =
          val tensor = s"blk.$l.ffn_${name}_exps.weight"
          check(tensor, experts.count, rows, cols)
          require(experts.count.toLong * rows <= Int.MaxValue, s"${g.tensor(tensor)} has too many expert rows")
        matrix("up", routed(l), latent)
        matrix("down", latent, routed(l))
        check(s"blk.$l.exp_probs_b.bias", experts.count)
    expect("expert_shared_count", 1)
    expect("expert_gating_func", ExpertGating.Sigmoid.code)
    require(optional[Int]("expert_group_count").forall(n => n == 0 || n == 1), "NemoChonk grouped expert selection is unsupported")
    val space = required[String]("router_bias_space")
    val biasSpace = RouterBiasSpace.parse(space).getOrElse(
      throw IllegalArgumentException(s"${key("router_bias_space")} is $space, expected score or logit"))
    require(required[Boolean]("expert_weights_norm"), "nemochonk.expert_weights_norm must be true")
    val routing = ExpertRouting(ExpertGating.Sigmoid, normalize = true,
      scale = fixed("expert_weights_scale", 3.16), biasSpace = biasSpace)

    ModelConfig(
      architecture = arch,
      dim = dim,
      ffnDim = dense.max.max(experts.hidden),
      heads = heads,
      attention = attention,
      vocabSize = vocab,
      trainedContext = context,
      normEps = fixed("attention.layer_norm_rms_epsilon", 1e-5),
      layerNormEps = fixed("attention.layer_norm_epsilon", 1e-6),
      attentionScale = fixed("attention.scale", 1.0 / Math.sqrt(width), allowMissing = true),
      embeddingScale = 1f,
      logitScale = 1f,
      logitSoftCap = None,
      experts = Some(experts),
      expertRouting = routing,
      delta = Some(delta),
      recurrent = kv.map(_ == 0),
      indexer = Some(indexer),
      nemo = Some(NemoConfig(dense, routed, latent)),
    )
