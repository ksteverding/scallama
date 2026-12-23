package scallama.vision

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.GgufFile

private[scallama] object Gemma4TowerFixture:
  def withGemma4Tower[A](heads: Int, extra: Seq[Tensor] = Nil)(check: ImageInput => A): A =
    withFile(heads, extra = extra)(file => check(ImageInput.open(file, wholeLimit = 1, orderedLimit = 1, orderedFloor = 1).get))

  /** The encoder's file, for a model whose rows are `dim` wide. */
  def withFile[A](heads: Int, dim: Int = 2, extra: Seq[Tensor] = Nil)(check: GgufFile => A): A =
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("gemma4v"),
      "clip.vision.patch_size" -> Meta.Num(1),
      "clip.vision.projector.scale_factor" -> Meta.Num(1),
      "clip.vision.embedding_length" -> Meta.Num(4),
      "clip.vision.attention.head_count" -> Meta.Num(heads),
      "clip.vision.block_count" -> Meta.Num(1),
      "clip.vision.projection_dim" -> Meta.Num(dim),
    )
    // Zero block weights leave the learned position as the only patch state.
    val block = Seq("attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_gate", "ffn_down")
      .map(name => Tensor(s"v.blk.0.$name.weight", Seq(4, 4))) ++
      Seq("attn_q_norm", "attn_k_norm", "ln1", "attn_post_norm", "ln2", "ffn_post_norm")
        .map(name => Tensor(s"v.blk.0.$name.weight", Seq(4)))
    val tensors = Seq(
      Tensor("v.patch_embd.weight", Seq(4, 3, 1, 1)),
      Tensor("v.position_embd.weight", Seq(2, 1, 4), f32 = Seq(1f, 2f, 0f, 0f, 0f, 0f, 0f, 0f)),
      Tensor("mm.input_projection.weight", Seq(dim, 4), f32 = Seq.tabulate(dim * 4)(i => if i % 5 == 0 then 1f else 0f)),
    )
    MadeUpGguf.withFile(metadata, block ++ tensors ++ extra)(check)
