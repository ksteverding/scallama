package scallama.model

import scallama.{Fixtures, Inkling2Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import java.lang.foreign.{Arena, MemorySegment}
import scala.util.Using

/** A seeded Inkling 2 DSpark draft paired with `Inkling2Fixtures.tiny`.
  *
  * @param published whether matrix weights use BF16 as in the published file instead of F32
  */
private[scallama] final case class TinyDSpark(
    layers: Int = 3,
    heads: Int = 4,
    kvHeads: Int = 2,
    headDim: Int = 16,
    hidden: Int = 96,
    window: Int = 13,
    windowed: Vector[Boolean] = Vector(true, false, true),
    blockSize: Int = 8,
    targetLayers: Vector[Int] = Vector(1, 7, 13, 16),
    rank: Int = 16,
    theta: Float = 1000000f,
    eps: Float = 1e-6f,
    published: Boolean = false,
    seed: Long = 29L,
):
  import TinyDSpark.{bf16, targetInfo, DraftModel}

  val dim: Int     = targetInfo.dim
  val context: Int = targetInfo.context
  val vocab: Int   = targetInfo.vocab
  val softCap: Float = targetInfo.softCap
  val qDim: Int    = heads * headDim
  val kvDim: Int   = kvHeads * headDim
  val jointIn: Int = 2 * rank + 2 * dim
  val jointOut: Int = 3 * rank
  val preceding: Int = window - 1
  val stateWidth: Int = targetLayers.size * dim

  private def format(name: String): GgmlType =
    if !published || name.endsWith("norm.weight") || name.endsWith(".bias") || name.endsWith("ctx_mix.weight") then GgmlType.F32
    else GgmlType.BF16

  private def softmax(raw: Array[Float]): Array[Float] =
    val top = raw.max
    val exps = raw.map(v => Math.exp((v - top).toDouble))
    val total = exps.sum
    exps.map(v => (v / total).toFloat)

  private def weights(tensors: Seq[Tensor]): Seq[Tensor] = tensors.map { t =>
    val gain = t.name.endsWith("norm.weight")
    val mix  = t.name.endsWith("ctx_mix.weight")
    val scale =
      if gain then 0.15f
      else if mix then 0.8f
      else if t.name == "mask_embd.weight" || t.name == "markov_w2.bias" || t.name == "joint_proj.bias" then 0.35f
      else if t.name == "markov_w1.weight" then 0.5f
      else (0.8 / Math.sqrt(t.dims.last)).toFloat
    val own  = seed ^ s"dspark.${t.name}".hashCode.toLong
    val data = Fixtures.randomVector(t.dims.product, own, scale)
    val values =
      if gain then data.map(_ + 1f)
      else if mix then softmax(data)
      else data
    format(t.name) match
      case GgmlType.BF16 => t.copy(tpe = GgmlType.BF16, raw = bf16(values))
      case _             => t.copy(f32 = values.toIndexedSeq)
  }

  lazy val draft: DraftModel =
    val header = Map[String, Meta](
      "general.architecture" -> Meta.Str(Architecture.Dflash.id),
      "dflash.block_count" -> Meta.Num(layers),
      "dflash.context_length" -> Meta.Num(context),
      "dflash.embedding_length" -> Meta.Num(dim),
      "dflash.feed_forward_length" -> Meta.Num(hidden),
      "dflash.attention.head_count" -> Meta.Num(heads),
      "dflash.attention.head_count_kv" -> Meta.Num(kvHeads),
      "dflash.attention.key_length" -> Meta.Num(headDim),
      "dflash.attention.value_length" -> Meta.Num(headDim),
      "dflash.rope.dimension_count" -> Meta.Num(headDim),
      "dflash.rope.freq_base" -> Meta.Real(theta),
      "dflash.attention.layer_norm_rms_epsilon" -> Meta.Real(eps),
      "dflash.attention.sliding_window" -> Meta.Num(window),
      "dflash.attention.sliding_window_pattern" -> Meta.Bools(windowed),
      "dflash.final_logit_softcapping" -> Meta.Real(softCap),
      "dflash.block_size" -> Meta.Num(blockSize),
      "dflash.target_layers" -> Meta.Ints(targetLayers),
      "dflash.sample_from_anchor" -> Meta.Bool(false),
      "dflash.has_markov_context" -> Meta.Bool(true),
      "dflash.has_confidence_head" -> Meta.Bool(false),
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> Meta.Str("inkling2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(targetInfo.tokens),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(targetInfo.eos),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(targetInfo.bos),
      "tokenizer.ggml.mask_token_id" -> Meta.Num(0),
    )
    val perLayer = for i <- 0 until layers; t <- Seq(
      Tensor(s"blk.$i.ctx_mix.weight", Seq(targetLayers.size)),
      Tensor(s"blk.$i.ctx_norm.weight", Seq(dim)),
      Tensor(s"blk.$i.attn_norm.weight", Seq(dim)),
      Tensor(s"blk.$i.ffn_norm.weight", Seq(dim)),
      Tensor(s"blk.$i.attn_q_norm.weight", Seq(headDim)),
      Tensor(s"blk.$i.attn_k_norm.weight", Seq(headDim)),
      Tensor(s"blk.$i.attn_k_ctx_norm.weight", Seq(headDim)),
      Tensor(s"blk.$i.attn_k_ctx.weight", Seq(kvDim, dim)),
      Tensor(s"blk.$i.attn_v_ctx.weight", Seq(kvDim, dim)),
      Tensor(s"blk.$i.attn_k.weight", Seq(kvDim, dim)),
      Tensor(s"blk.$i.attn_v.weight", Seq(kvDim, dim)),
      Tensor(s"blk.$i.attn_q.weight", Seq(qDim, dim)),
      Tensor(s"blk.$i.attn_output.weight", Seq(dim, qDim)),
      Tensor(s"blk.$i.ffn_gate.weight", Seq(hidden, dim)),
      Tensor(s"blk.$i.ffn_up.weight", Seq(hidden, dim)),
      Tensor(s"blk.$i.ffn_down.weight", Seq(dim, hidden)),
    ) yield t
    val root = Seq(
      Tensor("token_embd_norm.weight", Seq(dim)),
      Tensor("output_norm.weight", Seq(dim)),
      Tensor("markov_ctx_norm.weight", Seq(dim)),
      Tensor("markov_ctx_mix.weight", Seq(targetLayers.size)),
      Tensor("mask_embd.weight", Seq(blockSize - 1, dim)),
      Tensor("joint_proj.weight", Seq(jointOut, jointIn)),
      Tensor("joint_proj.bias", Seq(jointOut)),
      Tensor("markov_w1.weight", Seq(vocab, rank)),
      Tensor("markov_w2.weight", Seq(vocab, rank)),
      Tensor("markov_w2.bias", Seq(vocab)),
    )
    DraftModel(header, weights(perLayer ++ root))

  def withFiles[A](run: (GgufFile, GgufFile) => A): A =
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny))(t => draft.withFile(d => run(t, d)))

private[scallama] object TinyDSpark:
  final case class TargetInfo(dim: Int, context: Int, vocab: Int, softCap: Float, eos: Int, bos: Int, tokens: Seq[String])

  lazy val targetInfo: TargetInfo = Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
    val config = ModelConfig.fromGguf(file)
    TargetInfo(
      dim = config.dim,
      context = config.trainedContext,
      vocab = config.vocabSize,
      softCap = config.logitSoftCap.get,
      eos = file[Int]("tokenizer.ggml.eos_token_id"),
      bos = file[Int]("tokenizer.ggml.bos_token_id"),
      tokens = file[IArray[String]]("tokenizer.ggml.tokens").toSeq,
    )
  }

  private def bf16(values: Array[Float]): Seq[Byte] =
    values.toIndexedSeq.flatMap { v =>
      val bits = java.lang.Float.floatToIntBits(v) >>> 16
      Seq(bits.toByte, (bits >>> 8).toByte)
    }

  final case class DraftModel(metadata: Map[String, Meta], tensors: Seq[Tensor]):
    private lazy val values = tensors.iterator.map(t => t.name -> (if t.raw.isEmpty then t.f32.toArray else decoded(t))).toMap
    private def decoded(t: Tensor): Array[Float] =
      val data = Arena.ofAuto().allocate(t.raw.length, 64).copyFrom(MemorySegment.ofArray(t.raw.toArray))
      val info = TensorInfo(t.name, IArray.from(t.dims), t.tpe, data)
      val out  = new Array[Float](t.dims.product)
      for row <- 0 until info.rows do Dequant.row(info, row, out, row * info.cols)
      out
    def apply(name: String): Array[Float] = values(name)
    def bytes: Array[Byte] = MadeUpGguf.bytes(metadata.toSeq, tensors)
    def withFile[A](run: GgufFile => A): A = MadeUpGguf.withFile(metadata.toSeq, tensors)(run)
