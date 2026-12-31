package scallama.model

import scallama.backend.{ExpertGating, ExpertRouting, MambaShape}
import scala.annotation.unroll
import scallama.gguf.{Dequant, GgmlType, GgufFile, GgufSummary, MetaReader, MetaValue, TensorInfo}

/** Each physical block has one input norm and adds one result to the residual. Only a Mamba
  * block has a recurrent slot. An attention block stores its KV cache under the block number.
  */
enum LightningBlock:
  case Mamba(slot: Int)
  case Attention, Experts

/** The target's blocks. A file may have a prediction block behind them: attention, then experts
  * (`PredictionBlock`).
  *
  * @param prediction the attention of that block
  * @param latent     the width of the routed experts, where it is not the model's
  */
final case class LightningConfig(mamba: MambaShape, blocks: IArray[LightningBlock], @unroll prediction: Option[AttentionShape] = None,
    @unroll latent: Option[Int] = None):
  /** The two halves of the prediction block as blocks of a model of their own. */
  private[model] def predictor: LightningConfig =
    copy(blocks = IArray(LightningBlock.Attention, LightningBlock.Experts), prediction = None)

object LightningConfig:
  import GgmlType.{BF16, F32, F8_E4M3}
  import LightningBlock.*

  private val arch = Architecture.NemotronHMoe
  private val prefix = s"${arch.id}."
  private val blockLists = Seq(prefix + "attention.head_count_kv", prefix + "feed_forward_length")
  private val latentWidth = prefix + "moe_latent_size"
  private val inputNorm = "attn_norm.weight"

  // Other Nemotron-H variants can share the GGUF architecture name. Never drop a setting
  // silently if it would change the pass through Lightning.
  private val parameters = Set(
    "block_count", "context_length", "embedding_length", "vocab_size", "feed_forward_length", "nextn_predict_layers",
    "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
    "attention.layer_norm_rms_epsilon", "attention.layer_norm_epsilon", "attention.causal",
    "rope.dimension_count", "rope.freq_base", "rope.scaling.finetuned",
    "ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.inner_size", "ssm.time_step_rank",
    "moe_latent_size",
    "expert_count", "expert_used_count", "expert_group_count", "expert_group_used_count", "expert_shared_count",
    "expert_feed_forward_length", "expert_shared_feed_forward_length", "expert_weights_norm", "expert_weights_scale",
    "expert_gating_func",
  )

  /** The directory and list lengths identify the trailing block for display. Loading also
    * checks the list entries and every tensor's shape and storage type.
    */
  private[scallama] def hasPrediction(summary: GgufSummary): Boolean =
    summary.string("general.architecture").contains(arch.id) && summary.number(prefix + "nextn_predict_layers").contains(1L) &&
      summary.number(prefix + "block_count").exists { count =>
        count > 1 && count.isValidInt && blockLists.forall(key => summary.lists.get(key).contains(count)) && {
          val last = s"blk.${count - 1}."
          val names = summary.tensors.filter(n => n.startsWith(last) || n.contains(".nextn.") || n.startsWith("nextn."))
          names == (predictor(summary.number(latentWidth).isDefined).keySet + inputNorm).map(last + _)
        }
      }

  private[scallama] def hasPrediction(file: GgufFile): Boolean =
    val lengths = blockLists.flatMap(key => file.get[IArray[Int]](key).map(values => key -> values.length.toLong))
    hasPrediction(GgufSummary(file.metadata, file.storedTensors.keySet, lengths.toMap))

  private[model] def fromGguf(g: GgufFile): ModelConfig =
    def required[A: MetaReader](name: String): A = g[A](prefix + name)
    def optional[A: MetaReader](name: String): Option[A] = Option.when(g.metadata.contains(prefix + name))(required[A](name))
    def positive(name: String): Int =
      val n = required[Int](name)
      require(n > 0, s"$prefix$name must be positive, got $n")
      n
    def expect(name: String, expected: Int): Unit =
      val n = required[Int](name)
      require(n == expected, s"$prefix$name is $n, expected $expected")
    def positiveReal(name: String): Float =
      g.metadata.get(prefix + name) match
        case Some(MetaValue.Real(n)) if n.isFinite && n > 0.0 && n.toFloat.isFinite && n.toFloat > 0f => n.toFloat
        case _ => throw IllegalArgumentException(s"$prefix$name must be a positive finite real number")

    val predicted = optional[Int]("nextn_predict_layers").getOrElse(0)
    require(predicted == 0 || predicted == 1, s"${prefix}nextn_predict_layers is $predicted, expected 0 or 1")
    require(optional[Boolean]("attention.causal").forall(identity), s"${prefix}attention.causal must be true")
    require(!g.metadata.contains("general.type") || g[String]("general.type") == "model", "Lightning needs the text model GGUF")
    for k <- g.metadata.keysIterator do
      require(!k.startsWith("prism.hadamard.") && (!k.startsWith(prefix) || parameters(k.stripPrefix(prefix))),
        s"unsupported Lightning parameter $k")

    val declared = positive("block_count")
    require(declared > predicted, s"${prefix}nextn_predict_layers leaves no target blocks")
    val layers = declared - predicted
    def perBlock(name: String): IArray[Int] =
      val entries = required[IArray[Int]](name)
      require(entries.length == declared, s"$prefix$name has ${entries.length} entries for ${prefix}block_count $declared")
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
    val latent = optional[Int]("moe_latent_size").map { n =>
      require(n > 0, s"${prefix}moe_latent_size must be positive, got $n")
      n
    }
    val shared = positive("expert_shared_feed_forward_length")
    expect("expert_shared_count", 1)
    expect("expert_group_count", 1)
    expect("expert_group_used_count", 1)
    val count = positive("expert_count")
    require(count <= ExpertRouting.MostExperts, s"${prefix}expert_count is $count, expected at most ${ExpertRouting.MostExperts}")
    val used = positive("expert_used_count")
    require(used <= ExpertRouting.MostUsed, s"${prefix}expert_used_count is $used, expected at most ${ExpertRouting.MostUsed}")
    val experts = ExpertShape(count, used, positive("expert_feed_forward_length"))
    val expertWidth = latent.getOrElse(dim)
    require(experts.count.toLong * expertWidth.max(experts.hidden) <= Int.MaxValue, s"${prefix}expert_count gives too many expert rows")
    require(optional[Int]("expert_gating_func").forall(_ == ExpertGating.Sigmoid.code), s"${prefix}expert_gating_func must be sigmoid")
    require(required[Boolean]("expert_weights_norm"), s"${prefix}expert_weights_norm must be true")
    val routing = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = positiveReal("expert_weights_scale"))
    val rms = "attention.layer_norm_rms_epsilon"
    val fallback = "attention.layer_norm_epsilon"
    val eps = positiveReal(if g.metadata.contains(prefix + rms) then rms else fallback)
    if g.metadata.contains(prefix + rms) && g.metadata.contains(prefix + fallback) then
      val other = positiveReal(fallback)
      require(eps == other, s"$prefix$rms ($eps) disagrees with $prefix$fallback ($other)")

    // The predictor alone combines attention and experts in a single block.
    for i <- 0 until declared do
      require(g.tensors.contains(s"blk.$i.$inputNorm"), s"${prefix}block_count $declared needs blk.$i.$inputNorm")
      require(kv(i) >= 0 && (kv(i) == 0 || heads % kv(i) == 0),
        s"blk.$i has ${prefix}attention.head_count_kv ${kv(i)} for $heads query heads")
      require(ffn(i) == 0 || ffn(i) == experts.hidden,
        s"blk.$i has ${prefix}feed_forward_length ${ffn(i)}, expected zero or expert_feed_forward_length ${experts.hidden}")
      if i == layers then
        require(kv(i) > 0 && ffn(i) > 0, s"${prefix}nextn_predict_layers requires attention and experts in blk.$i")
      else require(kv(i) == 0 || ffn(i) == 0, s"blk.$i has both attention.head_count_kv and feed_forward_length, unsupported MTP layout")
    val recurrent = IArray.tabulate(layers)(i => kv(i) == 0 && ffn(i) == 0)
    val before = recurrent.iterator.scanLeft(0)((slot, active) => if active then slot + 1 else slot).toArray
    val blocks = IArray.tabulate[LightningBlock](layers) { i =>
      if recurrent(i) then Mamba(before(i))
      else if kv(i) > 0 then Attention
      else Experts
    }
    // The file has both rotary fields even though no coordinates rotate.
    val attention = kv.map(n => AttentionShape(width, n, ModelConfig.Unlimited, 10000f, ropeFactors = false, rotated = Some(0)))
    checkDirectory(g, dim, vocab, query, attention, mamba, experts, shared, latent, blocks)
    require(recurrent.contains(true), "Lightning requires a Mamba block")
    require(blocks.contains(Attention), "Lightning requires an attention block")
    require(blocks.contains(Experts), "Lightning requires an expert block")
    ModelConfig(
      architecture = arch,
      dim = dim,
      ffnDim = shared.max(experts.hidden),
      heads = heads,
      attention = attention.take(layers),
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
      lightning = Some(LightningConfig(mamba, blocks, attention.lift(layers), latent)),
    )

  private enum Storage(val holds: String):
    case Float32 extends Storage("F32")
    /** The store file has the router of its prediction block in BF16. */
    case Router extends Storage("F32 or BF16")
    case Matrix extends Storage("matrix")

    def allows(t: TensorInfo): Boolean = this match
      case Float32 => t.tpe == F32
      case Router  => t.tpe == F32 || t.tpe == BF16
      case Matrix  => t.tpe != F8_E4M3 && t.cols % t.tpe.blockElems == 0

  private final case class Signature(storage: Storage, shape: Int*)

  /** What the shapes of an attention or an expert block follow from. */
  private final case class Block(dim: Int, query: Int, keys: Int, experts: ExpertShape, shared: Int, latent: Option[Int]):
    val expertWidth: Int = latent.getOrElse(dim)

  private type Rule = Block => Signature
  import Storage.{Float32, Matrix, Router}
  private val projections: Map[String, Rule] = Map(
    "attn_q.weight" -> (b => Signature(Matrix, b.query, b.dim)),
    "attn_k.weight" -> (b => Signature(Matrix, b.keys, b.dim)),
    "attn_v.weight" -> (b => Signature(Matrix, b.keys, b.dim)),
    "attn_output.weight" -> (b => Signature(Matrix, b.dim, b.query)),
  )
  private def feed(latent: Boolean): Map[String, Rule] =
    val ordinary = Map[String, Rule](
      "ffn_gate_inp.weight" -> (b => Signature(Float32, b.experts.count, b.dim)),
      "exp_probs_b.bias" -> (b => Signature(Float32, b.experts.count)),
      "ffn_up_exps.weight" -> (b => Signature(Matrix, b.experts.count, b.experts.hidden, b.expertWidth)),
      "ffn_down_exps.weight" -> (b => Signature(Matrix, b.experts.count, b.expertWidth, b.experts.hidden)),
      "ffn_up_shexp.weight" -> (b => Signature(Matrix, b.shared, b.dim)),
      "ffn_down_shexp.weight" -> (b => Signature(Matrix, b.dim, b.shared)),
    )
    if !latent then ordinary
    else ordinary ++ Map[String, Rule](
      "ffn_latent_down.weight" -> (b => Signature(Matrix, b.expertWidth, b.dim)),
      "ffn_latent_up.weight" -> (b => Signature(Matrix, b.dim, b.expertWidth)),
    )
  private def predictor(latent: Boolean): Map[String, Rule] = projections ++ feed(latent) ++ Map[String, Rule](
    "ffn_gate_inp.weight" -> (b => Signature(Router, b.experts.count, b.dim)),
    "post_attention_norm.weight" -> (b => Signature(Float32, b.dim)),
    "nextn.enorm.weight" -> (b => Signature(Float32, b.dim)),
    "nextn.hnorm.weight" -> (b => Signature(Float32, b.dim)),
    "nextn.shared_head_norm.weight" -> (b => Signature(Float32, b.dim)),
    "nextn.eh_proj.weight" -> (b => Signature(Matrix, b.dim, 2 * b.dim)),
  )

  /** Check the whole directory before any weights are placed. Norms, routers, biases and Mamba
    * parameters must be F32, except for the prediction block's router. Matrices may use any
    * block-aligned quantization except F8_E4M3.
    */
  private def checkDirectory(g: GgufFile, dim: Int, vocab: Int, query: Int, attention: IArray[AttentionShape],
      mamba: MambaShape, experts: ExpertShape, shared: Int, latent: Option[Int], blocks: IArray[LightningBlock]): Unit =
    val globals = Map("token_embd.weight" -> Signature(Matrix, vocab, dim), "output.weight" -> Signature(Matrix, vocab, dim),
      "output_norm.weight" -> Signature(Float32, dim))
    val recurrence = Map(
      "ssm_in.weight" -> Signature(Matrix, mamba.projected, dim),
      "ssm_conv1d.weight" -> Signature(Float32, mamba.mixedDim, mamba.kernel),
      "ssm_conv1d.bias" -> Signature(Float32, mamba.mixedDim),
      "ssm_dt.bias" -> Signature(Float32, mamba.heads),
      "ssm_a" -> Signature(Float32, mamba.heads, 1),
      "ssm_d" -> Signature(Float32, mamba.heads, 1),
      "ssm_norm.weight" -> Signature(Float32, mamba.groups, mamba.groupDim),
      "ssm_out.weight" -> Signature(Matrix, dim, mamba.inner),
    )
    val expected = globals ++ attention.indices.flatMap { i =>
      val block = Block(dim, query, attention(i).kvHeads * attention(i).headDim, experts, shared, latent)
      def signatures(rules: Map[String, Rule]) = rules.map((name, rule) => name -> rule(block))
      val branch = blocks.lift(i) match
        case Some(Mamba(_))  => recurrence
        case Some(Experts)   => signatures(feed(latent.isDefined))
        case Some(Attention) => signatures(projections)
        case None            => signatures(predictor(latent.isDefined))
      (branch + (inputNorm -> Signature(Float32, dim))).map((name, signature) => s"blk.$i.$name" -> signature)
    }
    for name <- g.tensors.keysIterator do
      require(expected.contains(name), s"unsupported Lightning tensor $name")
    for (name, signature) <- expected do
      val t = g.tensor(name)
      require(t.shape.sameElements(signature.shape) && signature.storage.allows(t),
        s"unexpected $t, expected ${signature.shape.mkString("[", "×", "]")} ${signature.storage.holds}")
    // Weights that are not loaded are not read here. The prediction block's own correction is
    // checked where that block is loaded (`LightningWeights`).
    for i <- blocks.indices if blocks(i) == Experts do
      val name = s"blk.$i.exp_probs_b.bias"
      require(Dequant.all(g.tensor(name)).forall(_.isFinite), s"$name must be finite")
