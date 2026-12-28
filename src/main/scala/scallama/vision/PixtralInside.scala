package scallama.vision

import java.lang.foreign.MemorySegment
import scala.collection.immutable.VectorMap
import scallama.backend.RopePairing
import scallama.gguf.{Dequant, GgmlType, GgufFile, MetaValue, TensorInfo}
import scallama.model.Architecture

/** The Pixtral encoder inside a Mistral 3 model file, as the Ollama store has them. The
  * weights of the publisher's projector appear under other names. Two things differ. Its
  * queries and keys use the order of the publisher's own checkpoint, where a rotary pair is
  * one component of each half of a head. And the vector between two rows of a picture is not
  * stored again: it is the model's own embedding of `[IMG_BREAK]`.
  */
private[scallama] object PixtralInside:
  private val Family = Architecture.Mistral3.id

  /** The tensor that shows that a model file has such an encoder. */
  val Merger = "mm.patch_merger.merging_layer.weight"

  private val Whole = Map("v.patch_conv" -> "v.patch_embd", "v.encoder_norm" -> "v.pre_ln", "mm.norm" -> "mm.input_norm",
    "mm.patch_merger.merging_layer" -> "mm.patch_merger", "mm.linear_1" -> "mm.1", "mm.linear_2" -> "mm.2")
  private val InBlock = Map("attn_norm" -> "ln1", "ffn_norm" -> "ln2", "attn_output" -> "attn_out")

  // Values these files leave out; every projector of the family has the same ones.
  private val NormEps = 1e-5
  private val Mean    = IArray(0.48145466f, 0.4578275f, 0.40821073f)
  private val Std     = IArray(0.26862954f, 0.26130258f, 0.27577711f)

  def of(file: GgufFile, family: String, tokenLimit: Int): Option[PixtralVision] =
    Option.when(family == Family && file.tensors.contains(Merger))(PixtralVision(presented(file), tokenLimit, RopePairing.SplitHalf))

  /** Whether a tensor of a model file belongs to its encoder. */
  def owns(name: String): Boolean = name.startsWith("v.") || name.startsWith("mm.")

  private def renamed(name: String): String =
    val stem = name.stripSuffix(".weight")
    val own = stem.split('.') match
      case Array("v", "blk", block, part) => s"v.blk.$block.${InBlock.getOrElse(part, part)}"
      case _                              => Whole.getOrElse(stem, stem)
    own + name.drop(stem.length)

  private def presented(file: GgufFile): GgufFile =
    def number(key: String, from: String) = s"clip.vision.$key" -> MetaValue.Num(ImageInput.positive(file, s"$Family.$from"))
    val metadata = VectorMap(
      "general.architecture" -> MetaValue.Str("clip"),
      "general.type" -> MetaValue.Str("mmproj"),
      "clip.projector_type" -> MetaValue.Str(PixtralVision.Kind),
      "clip.has_vision_encoder" -> MetaValue.Bool(true),
      "clip.use_silu" -> MetaValue.Bool(true),
      "clip.rope.freq_base" -> MetaValue.Real(file[Float](s"$Family.vision.rope.freq_base")),
      "clip.vision.attention.layer_norm_epsilon" -> MetaValue.Real(NormEps),
      "clip.vision.image_mean" -> MetaValue.Reals(Mean),
      "clip.vision.image_std" -> MetaValue.Reals(Std),
      number("spatial_merge_size", "spatial_merge_size"),
    ) ++ Seq("image_size", "patch_size", "embedding_length", "feed_forward_length", "block_count", "attention.head_count").map(key => number(key, s"vision.$key"))
    val parts = file.tensors.valuesIterator.filter(t => owns(t.name)).map(t => renamed(t.name) -> t.copy(name = renamed(t.name)))
    file.presented(metadata, VectorMap.from(parts) + (PixtralVision.Break -> rowBreak(file)))

  private def rowBreak(file: GgufFile): TensorInfo =
    val token = file[IArray[String]]("tokenizer.ggml.tokens").indexOf(PixtralVision.BreakToken)
    require(token >= 0, s"the image encoder in this file needs the token ${PixtralVision.BreakToken}")
    val rows = file.tensor("token_embd.weight")
    val row = new Array[Float](rows.cols)
    Dequant.range(rows, token.toLong * rows.cols, rows.cols, row, 0)
    TensorInfo(PixtralVision.Break, IArray(rows.cols), GgmlType.F32, MemorySegment.ofArray(row))
