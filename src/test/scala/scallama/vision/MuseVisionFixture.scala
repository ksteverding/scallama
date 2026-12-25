package scallama.vision

import scallama.MadeUpGguf.{Meta, Tensor}

/** A small image encoder of Muse Glimmer 1.5 whose rows are `dim` wide: cells of 4 by 4 pixels, two layers. */
private[scallama] object MuseVisionFixture:
  private val (width, heads, hidden, middle, side, patch) = (16, 2, 32, 8, 2, 2)

  private def shapes(dim: Int): Seq[(String, Seq[Int])] =
    val layers = (0 until 2).flatMap { i =>
      Seq("attn_q" -> width, "attn_k" -> width, "attn_v" -> width, "attn_out" -> width, "ffn_up" -> hidden, "ffn_down" -> width).flatMap { (part, out) =>
        val in = if part == "ffn_down" then hidden else width
        Seq(s"v.blk.$i.$part.weight" -> Seq(out, in), s"v.blk.$i.$part.bias" -> Seq(out))
      } ++ Seq("ln1", "ln2").flatMap(norm => Seq(s"v.blk.$i.$norm.weight" -> Seq(width), s"v.blk.$i.$norm.bias" -> Seq(width)))
    }
    Seq("v.patch_embd.weight" -> Seq(width, 3, patch, patch), "v.patch_embd.weight.1" -> Seq(width, 3, patch, patch),
      "v.position_embd.weight" -> Seq(side * side, width), "v.pre_ln.weight" -> Seq(width), "v.pre_ln.bias" -> Seq(width),
      "v.post_ln.weight" -> Seq(width), "v.post_ln.bias" -> Seq(width)) ++ layers ++
      Seq("mm.0.weight" -> Seq(middle, 4 * width), "mm.1.weight" -> Seq(middle, middle), "mm.2.weight" -> Seq(dim, middle))

  /** The made-up weights: the `t`th tensor is a sine of its own, about one for a gain. */
  def tensors(dim: Int): Seq[Tensor] = shapes(dim).zipWithIndex.map { case ((name, dims), t) =>
    val gain = name.matches(".*ln[12]?\\.weight")
    val published = Seq.tabulate(dims.product)(i => ((if gain then 1.0 else 0.0) + (if gain then 0.1 else 0.4) * Math.sin(0.7 * i * (1 + 0.01 * t) + t)).toFloat)
    Tensor(name, dims, f32 = if name.matches(".*attn_[qk]\\..*") then paired(published, dims.head) else published)
  }

  /** The rows of queries or keys as a projector file orders them: the two that turn together, half a
    * head apart in the published weights, are neighbours.
    */
  private def paired(values: Seq[Float], rows: Int): Seq[Float] =
    val head = width / heads
    values.grouped(values.length / rows).toSeq.grouped(head).flatMap { of =>
      (0 until head / 2).flatMap(pair => of(pair) ++ of(pair + head / 2))
    }.toSeq

  def metadata(dim: Int, kind: String = MuseVision.Kind): Seq[(String, Meta)] = Seq(
    "general.architecture" -> Meta.Str("clip"),
    "clip.vision.projector_type" -> Meta.Str(kind),
    "clip.vision.patch_size" -> Meta.Num(patch),
    "clip.vision.spatial_merge_size" -> Meta.Num(2),
    "clip.vision.embedding_length" -> Meta.Num(width),
    "clip.vision.attention.head_count" -> Meta.Num(heads),
    "clip.vision.block_count" -> Meta.Num(2),
    "clip.vision.projection_dim" -> Meta.Num(dim),
    "clip.vision.attention.layer_norm_epsilon" -> Meta.Real(1e-5f),
  )
