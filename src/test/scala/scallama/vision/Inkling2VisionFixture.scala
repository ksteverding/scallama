package scallama.vision

import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.GgmlType

/** A small image encoder of Inkling 2 whose rows are `dim` wide: cells of 4 by 4 pixels, two layers. */
private[scallama] object Inkling2VisionFixture:
  private val (width, heads, hidden, middle, side, patch) = (16, 2, 32, 24, 3, 2)

  private def shapes(dim: Int): Seq[(String, Seq[Int])] =
    val layers = (0 until 2).flatMap { i =>
      Seq("attn_q" -> width, "attn_k" -> width, "attn_v" -> width, "attn_out" -> width, "ffn_up" -> hidden, "ffn_down" -> width).flatMap { (part, out) =>
        val in = if part == "ffn_down" then hidden else width
        Seq(s"v.blk.$i.$part.weight" -> Seq(out, in), s"v.blk.$i.$part.bias" -> Seq(out))
      } ++ Seq("ln1", "ln2").flatMap(norm => Seq(s"v.blk.$i.$norm.weight" -> Seq(width), s"v.blk.$i.$norm.bias" -> Seq(width))) ++
        Seq("ls1", "ls2").map(gain => s"v.blk.$i.$gain.weight" -> Seq(width))
    }
    Seq("v.class_embd" -> Seq(width), "v.class_position_embd.weight" -> Seq(width), "v.patch_embd.weight" -> Seq(width, 3, patch, patch),
      "v.position_embd.weight" -> Seq(side * side, width), "v.pre_ln.weight" -> Seq(width), "v.pre_ln.bias" -> Seq(width)) ++ layers ++
      Seq("mm.1.weight" -> Seq(middle, 4 * width), "mm.2.weight" -> Seq(dim, middle))

  /** The made-up weights: the `t`th tensor is a sine of its own, about one for the gain of a norm and a half for that
    * of a branch. The matrices of layers and projector are BF16, as in the model's own file.
    */
  def tensors(dim: Int): Seq[Tensor] = shapes(dim).zipWithIndex.map { case ((name, dims), t) =>
    val (middle, swing) = if name.matches(".*ln[12]?\\.weight") then (1.0, 0.1) else if name.matches(".*ls[12]\\.weight") then (0.5, 0.3) else (0.0, 0.4)
    val values = Seq.tabulate(dims.product)(i => (middle + swing * Math.sin(0.7 * i * (1 + 0.01 * t) + t)).toFloat)
    if name.matches("(v\\.blk|mm)\\..*weight") && dims.length == 2 then Tensor(name, dims, GgmlType.BF16, raw = values.flatMap(bf16))
    else Tensor(name, dims, f32 = values)
  }

  /** The upper half of a float, its low byte first. */
  private def bf16(value: Float): Seq[Byte] =
    val half = java.lang.Float.floatToRawIntBits(value) >>> 16
    Seq(half.toByte, (half >>> 8).toByte)

  def metadata(dim: Int): Seq[(String, Meta)] = Seq(
    "general.architecture" -> Meta.Str("clip"),
    "clip.vision.projector_type" -> Meta.Str(Inkling2Vision.Kind),
    "clip.vision.patch_size" -> Meta.Num(patch),
    "clip.vision.spatial_merge_size" -> Meta.Num(2),
    "clip.vision.embedding_length" -> Meta.Num(width),
    "clip.vision.attention.head_count" -> Meta.Num(heads),
    "clip.vision.block_count" -> Meta.Num(2),
    "clip.vision.projection_dim" -> Meta.Num(dim),
    "clip.vision.attention.layer_norm_epsilon" -> Meta.Real(1e-5f),
  )
