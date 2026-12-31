package scallama.model

import scallama.{Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.tokenizer.templates.MuseGlimmer
import java.lang.foreign.{Arena, MemorySegment}
import java.nio.{ByteBuffer, ByteOrder}

/** A Muse Glimmer target and its DFlash2 draft. The target owns both vocabulary tables.
  * The draft names the inputs of target layers, one past the outputs to collect.
  *
  * @param published whether the matrices have the formats of the published files instead of F32. The
  *                  rows of a Q4_K matrix need a multiple of 256 values
  */
private[scallama] final case class TinyDFlash(
    dim: Int = 32,
    headDim: Int = 8,
    heads: Int = 2,
    kvHeads: Int = 1,
    ffn: Int = 48,
    vocab: Int = 64,
    context: Int = 128,
    layers: Int = 2,
    targetLayers: Vector[Int] = Vector(1, 3),
    window: Int = 20,
    blockSize: Int = 16,
    group: Int = 16,
    rank: Int = 8,
    topK: Int = 16,
    published: Boolean = false,
    seed: Long = 17L,
):
  import TinyDFlash.{bf16, q4k, Model}

  val mask = vocab - 1
  val base = 500000f
  val eps = 1e-5f
  val qDim = heads * headDim
  val kvDim = kvHeads * headDim
  val targetDepth = MuseGlimmerFixture.layers
  /** The values that the draft reads for one row of the target. */
  val stateWidth = targetLayers.size * dim

  private val controls = MuseGlimmer.frameTokens :+ "<|mask|>"
  private val words =
    val letters = (('a' to 'z') ++ Seq('Ġ', 'Ċ') ++ ('0' to '9') ++ ('!' to '~')).distinct
    Vector.tabulate(vocab - controls.size)(i => letters.lift(i).fold(s"word$i")(_.toString)) ++ controls

  private def metadata(family: String, count: Int, pre: String): Map[String, Meta] = Map(
    "general.architecture" -> Meta.Str(family),
    s"$family.block_count" -> Meta.Num(count),
    s"$family.context_length" -> Meta.Num(context),
    s"$family.embedding_length" -> Meta.Num(dim),
    s"$family.feed_forward_length" -> Meta.Num(ffn),
    s"$family.attention.head_count" -> Meta.Num(heads),
    s"$family.attention.head_count_kv" -> Meta.Num(kvHeads),
    s"$family.attention.key_length" -> Meta.Num(headDim),
    s"$family.attention.value_length" -> Meta.Num(headDim),
    s"$family.attention.layer_norm_rms_epsilon" -> Meta.Real(eps),
    s"$family.attention.sliding_window" -> Meta.Num(window),
    s"$family.rope.freq_base" -> Meta.Real(base),
    "tokenizer.ggml.model" -> Meta.Str("gpt2"),
    "tokenizer.ggml.pre" -> Meta.Str(pre),
    "tokenizer.ggml.tokens" -> Meta.Strings(words),
    "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(vocab - controls.size)(1) ++ controls.map(_ => 3)),
    "tokenizer.ggml.eos_token_id" -> Meta.Num(words.indexOf(MuseGlimmer.Eot)),
  )

  private def blocks(count: Int, extra: Seq[Tensor]): Seq[Tensor] =
    val common = Seq(
      Tensor("attn_norm.weight", Seq(dim)), Tensor("ffn_norm.weight", Seq(dim)),
      Tensor("attn_q_norm.weight", Seq(headDim)), Tensor("attn_k_norm.weight", Seq(headDim)),
      Tensor("attn_q.weight", Seq(qDim, dim)), Tensor("attn_output.weight", Seq(dim, qDim)),
      Tensor("attn_k.weight", Seq(kvDim, dim)), Tensor("attn_v.weight", Seq(kvDim, dim)),
      Tensor("ffn_gate.weight", Seq(ffn, dim)), Tensor("ffn_up.weight", Seq(ffn, dim)),
      Tensor("ffn_down.weight", Seq(dim, ffn)),
    )
    for i <- 0 until count; t <- common ++ extra yield t.copy(name = s"blk.$i.${t.name}")

  private def format(name: String): GgmlType =
    if !published || name.endsWith("norm.weight") || name.endsWith("_conv_base") then GgmlType.F32
    else if name.startsWith("selector_") || name.endsWith("_conv_proj.weight") then GgmlType.BF16
    else GgmlType.Q4_K

  // A seed per name keeps a tensor's values when another is added, removed or resized.
  private def weights(family: String, tensors: Seq[Tensor]): Seq[Tensor] = tensors.map { t =>
    val gain = t.name.endsWith("norm.weight")
    val scale =
      if gain then 0.15f
      else if t.name == "token_embd.weight" || t.name.endsWith("_conv_base") then 0.4f
      // The selector sums rank products, each with one value from each of these tables.
      else if t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight" then Math.pow(rank, -0.25).toFloat
      else (0.8 / Math.sqrt(t.dims.last)).toFloat
    val own  = seed ^ s"$family.${t.name}".hashCode.toLong
    def data = Fixtures.randomVector(t.dims.product, own, scale)
    format(t.name) match
      case GgmlType.Q4_K => t.copy(tpe = GgmlType.Q4_K, raw = q4k(t.dims.product, own, scale))
      case GgmlType.BF16 => t.copy(tpe = GgmlType.BF16, raw = bf16(data))
      case _             => t.copy(f32 = (if gain then data.map(_ + 1f) else data).toIndexedSeq)
  }

  lazy val target: Model =
    val header = metadata("muse-glimmer", targetDepth, "inkling2") ++ Map(
      "muse-glimmer.attention.sliding_window_pattern" -> Meta.Ints(MuseGlimmerFixture.windowPattern),
      "muse-glimmer.final_logit_softcapping" -> Meta.Real(MuseGlimmerFixture.logitSoftCap),
      "muse-glimmer.logit_scale" -> Meta.Real(MuseGlimmerFixture.logitScale),
    )
    val tables = Seq(
      Tensor("token_embd.weight", Seq(vocab, dim)), Tensor("output.weight", Seq(vocab, dim)),
      Tensor("output_norm.weight", Seq(dim)),
    )
    val extra = Seq(
      Tensor("attn_gate.weight", Seq(qDim, dim)),
      Tensor("post_attention_norm.weight", Seq(dim)), Tensor("post_ffw_norm.weight", Seq(dim)),
    )
    Model(header, weights("muse-glimmer", tables ++ blocks(targetDepth, extra)))

  lazy val draft: Model =
    val header = metadata("dflash", layers, "llama4") ++ Map(
      "tokenizer.ggml.mask_token_id" -> Meta.Num(mask),
      "dflash.block_size" -> Meta.Num(blockSize),
      "dflash.target_layers" -> Meta.Ints(targetLayers),
      "dflash.attention.causal" -> Meta.Bool(false),
      "dflash.attention.sliding_window_pattern" -> Meta.Bools(Seq.fill(layers)(true)),
      "dflash.conv_kernel_size" -> Meta.Num(2),
      "dflash.conv_group_size" -> Meta.Num(group),
      "dflash.selector_rank" -> Meta.Num(rank),
      "dflash.selector_top_k" -> Meta.Num(topK),
    )
    val tables = Seq(
      Tensor("fc.weight", Seq(dim, targetLayers.size * dim)),
      Tensor("enc.output_norm.weight", Seq(dim)), Tensor("output_norm.weight", Seq(dim)),
      Tensor("selector_hidden.weight", Seq(rank, dim)),
      Tensor("selector_predecessor.weight", Seq(vocab, rank)), Tensor("selector_successor.weight", Seq(vocab, rank)),
    )
    val convolutions = Seq("attn", "ffn").flatMap { part =>
      Seq(Tensor(s"${part}_conv_base", Seq(2, 2, dim)), Tensor(s"${part}_conv_proj.weight", Seq(4 * (dim / group), dim)))
    }
    Model(header, weights("dflash", tables ++ blocks(layers, convolutions)))

  def withFiles[A](run: (GgufFile, GgufFile) => A): A =
    target.withFile(t => draft.withFile(d => run(t, d)))

private[scallama] object TinyDFlash:
  /** Random Q4_K blocks whose values spread around zero by `scale`. All rows of a block have one step. */
  private def q4k(values: Int, seed: Long, scale: Float): Seq[Byte] =
    val (elems, bytes) = (GgmlType.Q4_K.blockElems, GgmlType.Q4_K.blockBytes)
    require(values % elems == 0, s"$values values are no whole blocks of $elems")
    // A value is step * 32 * (n - 7.5), with n evenly from 0 to 15, whose spread is the root of 21.25.
    val step   = scale / (32 * Math.sqrt(21.25)).toFloat
    val random = java.util.Random(seed)
    val data   = ByteBuffer.allocate(values / elems * bytes).order(ByteOrder.LITTLE_ENDIAN)
    val levels = new Array[Byte](elems / 2)
    for _ <- 0 until values / elems do
      random.nextBytes(levels)
      data.putShort(java.lang.Float.floatToFloat16(step)).putShort(java.lang.Float.floatToFloat16(step * 7.5f))
      // Eight scales and eight offsets of 32, in 6 bits each.
      for i <- 0 until 12 do data.put(if i < 8 then 0xa0.toByte else 0.toByte)
      data.put(levels): Unit
    data.array.toIndexedSeq

  private def bf16(values: Array[Float]): Seq[Byte] =
    values.toIndexedSeq.flatMap { v =>
      val bits = java.lang.Float.floatToIntBits(v) >>> 16
      Seq(bits.toByte, (bits >>> 8).toByte)
    }

  /** Copy the metadata or tensor list to make an invalid pair. The reference reads the F32
    * values directly so that it does not depend on how the reader interprets a tensor. Of
    * other formats it reads what `Dequant` makes of every row.
    */
  final case class Model(metadata: Map[String, Meta], tensors: Seq[Tensor]):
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
