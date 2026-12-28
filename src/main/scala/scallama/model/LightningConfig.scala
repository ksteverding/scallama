package scallama.model

import scallama.backend.{ExpertGating, ExpertRouting, MambaShape}
import scallama.gguf.{Dequant, GgmlType, GgufFile, MetaReader, MetaValue}

/** Each physical block has one input norm and adds one result to the residual. Only a Mamba
  * block has a recurrent slot. An attention block stores its KV cache under the block number.
  */
enum LightningBlock:
  case Mamba(slot: Int)
  case Attention, Experts

final case class LightningConfig(mamba: MambaShape, blocks: IArray[LightningBlock])

object LightningConfig:
  import LightningBlock.*

  // Experts per token, and the RMS epsilon. A file can give the epsilon under either
  // of two keys (research/nemotron-h.md).
  private inline val ExpertsUsed = 6
  private inline val RmsEpsilon = 1e-5

  // Other Nemotron-H variants can share the GGUF architecture name. Never drop a setting
  // silently if it would change the pass through Lightning.
  private val parameters = Set(
    "block_count", "context_length", "embedding_length", "vocab_size", "feed_forward_length", "nextn_predict_layers",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.layer_norm_rms_epsilon", "attention.layer_norm_epsilon", "attention.causal",
    "rope.dimension_count", "rope.freq_base", "rope.scaling.finetuned",
    "ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.inner_size", "ssm.time_step_rank",
    "expert_count", "expert_used_count", "expert_group_count", "expert_group_used_count", "expert_shared_count",
    "expert_feed_forward_length", "expert_shared_feed_forward_length", "expert_weights_norm", "expert_weights_scale",
    "expert_gating_func",
  )

  private[model] def fromGguf(g: GgufFile): ModelConfig =
    val arch = Architecture.NemotronHMoe
    val prefix = s"${arch.id}."
    def required[A: MetaReader](name: String): A = g[A](prefix + name)
    def optional[A: MetaReader](name: String): Option[A] = Option.when(g.metadata.contains(prefix + name))(required[A](name))
    def positive(name: String): Int =
      val n = required[Int](name)
      require(n > 0, s"$prefix$name must be positive, got $n")
      n
    def expect(name: String, expected: Int): Unit =
      val n = required[Int](name)
      require(n == expected, s"$prefix$name is $n, expected $expected")
    def fixed(name: String, expected: Double): Float =
      g.metadata.get(prefix + name) match
        case Some(MetaValue.Real(n)) if n == expected || n == expected.toFloat.toDouble => n.toFloat
        case _ => throw IllegalArgumentException(s"$prefix$name must be $expected")

    require(optional[Int]("nextn_predict_layers").forall(_ == 0), s"${prefix}nextn_predict_layers specifies unsupported MTP blocks")
    require(optional[Boolean]("attention.causal").forall(identity), s"${prefix}attention.causal must be true")
    require(!g.metadata.contains("general.type") || g[String]("general.type") == "model", "Lightning needs the text model GGUF")
    for k <- g.metadata.keysIterator do
      require(!k.startsWith("prism.hadamard.") && (!k.startsWith(prefix) || parameters(k.stripPrefix(prefix))),
        s"unsupported Lightning parameter $k")

    val layers = positive("block_count")
    def perBlock(name: String): IArray[Int] =
      val entries = required[IArray[Int]](name)
      require(entries.length == layers, s"$prefix$name has ${entries.length} entries for ${prefix}block_count $layers")
      entries
    val kv = perBlock("attention.head_count_kv")
    val ffn = perBlock("feed_forward_length")
    val heads = positive("attention.head_count")
    val width = positive("attention.key_length")
    expect("attention.value_length", width)
    val query = AttentionShape.checkedWidth(heads, width, prefix + "attention.head_count")

    val mamba = MambaShape(positive("ssm.inner_size"), positive("ssm.time_step_rank"), positive("ssm.state_size"),
      positive("ssm.group_count"), positive("ssm.conv_kernel"))
    val dim = positive("embedding_length")
    val vocab = positive("vocab_size")
    require(g.get[IArray[String]]("tokenizer.ggml.tokens").forall(_.length == vocab),
      s"${prefix}vocab_size $vocab disagrees with tokenizer.ggml.tokens")
    val shared = positive("expert_shared_feed_forward_length")
    expect("expert_shared_count", 1)
    expect("expert_group_count", 1)
    expect("expert_group_used_count", 1)
    val experts = ExpertShape(positive("expert_count"), required[Int]("expert_used_count"), positive("expert_feed_forward_length"))
    require(experts.used == ExpertsUsed, s"${prefix}expert_used_count is ${experts.used}, expected $ExpertsUsed")
    require(experts.count.toLong * dim.max(experts.hidden) <= Int.MaxValue, s"${prefix}expert_count gives too many expert rows")
    require(optional[Int]("expert_gating_func").forall(_ == ExpertGating.Sigmoid.code), s"${prefix}expert_gating_func must be sigmoid")
    require(required[Boolean]("expert_weights_norm"), s"${prefix}expert_weights_norm must be true")
    val routing = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = fixed("expert_weights_scale", 2.5))
    val rms = "attention.layer_norm_rms_epsilon"
    val fallback = "attention.layer_norm_epsilon"
    val eps = fixed(if g.metadata.contains(prefix + rms) then rms else fallback, RmsEpsilon)
    if g.metadata.contains(prefix + rms) && g.metadata.contains(prefix + fallback) then fixed(fallback, RmsEpsilon): Unit

    // Check every entry of the slot table against the directory and both metadata arrays.
    for i <- 0 until layers do
      require(g.tensors.contains(s"blk.$i.attn_norm.weight"), s"${prefix}block_count $layers needs blk.$i.attn_norm.weight")
      require(kv(i) >= 0 && (kv(i) == 0 || heads % kv(i) == 0),
        s"blk.$i has ${prefix}attention.head_count_kv ${kv(i)} for $heads query heads")
      require(ffn(i) == 0 || ffn(i) == experts.hidden,
        s"blk.$i has ${prefix}feed_forward_length ${ffn(i)}, expected zero or expert_feed_forward_length ${experts.hidden}")
      require(kv(i) == 0 || ffn(i) == 0, s"blk.$i has both attention.head_count_kv and feed_forward_length, unsupported MTP layout")
    val recurrent = IArray.tabulate(layers)(i => kv(i) == 0 && ffn(i) == 0)
    val before = recurrent.iterator.scanLeft(0)((slot, active) => if active then slot + 1 else slot).toArray
    val blocks = IArray.tabulate[LightningBlock](layers) { i =>
      if recurrent(i) then Mamba(before(i))
      else if kv(i) > 0 then Attention
      else Experts
    }
    // The file has both rotary fields even though no coordinates rotate.
    val attention = kv.map(n => AttentionShape(width, n, ModelConfig.Unlimited, 10000f, ropeFactors = false, rotated = Some(0)))
    checkDirectory(g, dim, vocab, query, attention, mamba, experts, shared, blocks)
    require(recurrent.contains(true), "Lightning requires a Mamba block")
    require(blocks.contains(Attention), "Lightning requires an attention block")
    require(blocks.contains(Experts), "Lightning requires an expert block")
    ModelConfig(
      architecture = arch,
      dim = dim,
      ffnDim = shared.max(experts.hidden),
      heads = heads,
      attention = attention,
      vocabSize = vocab,
      trainedContext = positive("context_length"),
      normEps = eps,
      attentionScale = (1.0 / Math.sqrt(width)).toFloat,
      embeddingScale = 1f,
      logitScale = 1f,
      logitSoftCap = None,
      experts = Some(experts),
      sharedExpertWidth = Some(shared),
      expertRouting = routing,
      recurrent = recurrent,
      lightning = Some(LightningConfig(mamba, blocks)),
    )

  private final case class Signature(tpe: GgmlType, shape: Int*)

  /** Check the whole directory before any weights are placed. In the Q4_0 file only the
    * routed pairs use four bits. The CPU fixture is F32 throughout.
    */
  private def checkDirectory(g: GgufFile, dim: Int, vocab: Int, query: Int, attention: IArray[AttentionShape],
      mamba: MambaShape, experts: ExpertShape, shared: Int, blocks: IArray[LightningBlock]): Unit =
    import GgmlType.{F32, Q4_0, Q8_0}
    val matrix = g.tensor("token_embd.weight").tpe
    require(matrix == F32 || matrix == Q8_0, s"unsupported Lightning token_embd.weight type $matrix")
    val routed = if matrix == F32 then F32 else Q4_0
    val globals = Map("token_embd.weight" -> Signature(matrix, vocab, dim), "output.weight" -> Signature(matrix, vocab, dim),
      "output_norm.weight" -> Signature(F32, dim))
    val recurrence = Map(
      "ssm_in.weight" -> Signature(matrix, mamba.projected, dim),
      "ssm_conv1d.weight" -> Signature(F32, mamba.mixedDim, mamba.kernel),
      "ssm_conv1d.bias" -> Signature(F32, mamba.mixedDim),
      "ssm_dt.bias" -> Signature(F32, mamba.heads),
      "ssm_a" -> Signature(F32, mamba.heads, 1),
      "ssm_d" -> Signature(F32, mamba.heads, 1),
      "ssm_norm.weight" -> Signature(F32, mamba.groups, mamba.groupDim),
      "ssm_out.weight" -> Signature(matrix, dim, mamba.inner),
    )
    val feed = Map(
      "ffn_gate_inp.weight" -> Signature(F32, experts.count, dim),
      "exp_probs_b.bias" -> Signature(F32, experts.count),
      "ffn_up_exps.weight" -> Signature(routed, experts.count, experts.hidden, dim),
      "ffn_down_exps.weight" -> Signature(routed, experts.count, dim, experts.hidden),
      "ffn_up_shexp.weight" -> Signature(matrix, shared, dim),
      "ffn_down_shexp.weight" -> Signature(matrix, dim, shared),
    )
    val expected = globals ++ blocks.indices.flatMap { i =>
      val branch = blocks(i) match
        case Mamba(_) => recurrence
        case Experts => feed
        case Attention =>
          val keys = attention(i).kvHeads * attention(i).headDim
          Map("attn_q.weight" -> Signature(matrix, query, dim), "attn_k.weight" -> Signature(matrix, keys, dim),
            "attn_v.weight" -> Signature(matrix, keys, dim), "attn_output.weight" -> Signature(matrix, dim, query))
      (branch + ("attn_norm.weight" -> Signature(F32, dim))).map((name, signature) => s"blk.$i.$name" -> signature)
    }
    for name <- g.storedTensors.keysIterator do
      require(expected.contains(name), s"unsupported Lightning tensor $name")
    for (name, signature) <- expected do
      val t = g.tensor(name)
      require(t.shape.sameElements(signature.shape) && t.tpe == signature.tpe,
        s"unexpected $t, expected ${signature.shape.mkString("[", "×", "]")} ${signature.tpe}")
      if name.endsWith(".exp_probs_b.bias") then require(Dequant.all(t).forall(_.isFinite), s"$name must be finite")
