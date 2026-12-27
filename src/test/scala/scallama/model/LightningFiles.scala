package scallama.model

import java.io.RandomAccessFile
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.MadeUpGguf.{Meta, Tensor, bytes}
import scallama.gguf.GgmlType.{Q4_0, Q8_0}
import scallama.gguf.GgufFile

private[scallama] object LightningFiles:
  private def withFile[A](write: Path => Unit)(run: GgufFile => A): A =
    val path = Files.createTempFile("lightning", ".gguf")
    try
      write(path)
      Using.resource(GgufFile.open(path))(run)
    finally Files.delete(path)

  def tiny[A](run: GgufFile => A): A =
    withFile { path =>
      Using.resource(getClass.getResourceAsStream("/nemotron-h/tiny.gguf"))(Files.copy(_, path, StandardCopyOption.REPLACE_EXISTING)): Unit
    }(run)

  /** The physical block map and tensor inventory of research/nemotron-h.md,
    * without the vocabulary strings or any weight data.
    */
  def header[A](run: GgufFile => A): A =
    val attention = Set(5, 12, 19, 26, 33, 42)
    val experts = Set(1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51)
    val settings = Seq(
      "block_count" -> Meta.Num(52), "context_length" -> Meta.Num(262144), "embedding_length" -> Meta.Num(2688),
      "vocab_size" -> Meta.Num(131072), "feed_forward_length" -> Meta.Ints(Seq.tabulate(52)(i => if experts(i) then 1856 else 0)),
      "attention.head_count" -> Meta.Num(32), "attention.head_count_kv" -> Meta.Ints(Seq.tabulate(52)(i => if attention(i) then 2 else 0)),
      "attention.key_length" -> Meta.Num(128), "attention.value_length" -> Meta.Num(128),
      "attention.layer_norm_rms_epsilon" -> Meta.Real(1e-5f), "attention.layer_norm_epsilon" -> Meta.Real(1e-5f),
      "rope.dimension_count" -> Meta.Num(84), "rope.freq_base" -> Meta.Real(10000f), "rope.scaling.finetuned" -> Meta.Bool(false),
      "ssm.conv_kernel" -> Meta.Num(4), "ssm.state_size" -> Meta.Num(128), "ssm.group_count" -> Meta.Num(8),
      "ssm.inner_size" -> Meta.Num(4096), "ssm.time_step_rank" -> Meta.Num(64),
      "expert_count" -> Meta.Num(128), "expert_used_count" -> Meta.Num(6), "expert_shared_count" -> Meta.Num(1),
      "expert_group_count" -> Meta.Num(1), "expert_group_used_count" -> Meta.Num(1),
      "expert_feed_forward_length" -> Meta.Num(1856), "expert_shared_feed_forward_length" -> Meta.Num(3712),
      "expert_weights_norm" -> Meta.Bool(true), "expert_weights_scale" -> Meta.Real(2.5f),
    )
    val metadata = ("general.architecture" -> Meta.Str("nemotron_h_moe")) +: settings.map((k, v) => s"nemotron_h_moe.$k" -> v)
    val globals = Seq(Tensor("token_embd.weight", Seq(131072, 2688), Q8_0), Tensor("output_norm.weight", Seq(2688)),
      Tensor("output.weight", Seq(131072, 2688), Q8_0))
    val mamba = Seq(
      Tensor("ssm_in.weight", Seq(10304, 2688), Q8_0), Tensor("ssm_out.weight", Seq(2688, 4096), Q8_0),
      Tensor("ssm_conv1d.weight", Seq(6144, 4)), Tensor("ssm_conv1d.bias", Seq(6144)), Tensor("ssm_dt.bias", Seq(64)),
      Tensor("ssm_a", Seq(64, 1)), Tensor("ssm_d", Seq(64, 1)), Tensor("ssm_norm.weight", Seq(8, 512)),
    )
    val projections = Seq(
      Tensor("attn_q.weight", Seq(4096, 2688), Q8_0), Tensor("attn_k.weight", Seq(256, 2688), Q8_0),
      Tensor("attn_v.weight", Seq(256, 2688), Q8_0), Tensor("attn_output.weight", Seq(2688, 4096), Q8_0),
    )
    val feed = Seq(
      Tensor("ffn_gate_inp.weight", Seq(128, 2688)), Tensor("exp_probs_b.bias", Seq(128)),
      Tensor("ffn_up_exps.weight", Seq(128, 1856, 2688), Q4_0), Tensor("ffn_down_exps.weight", Seq(128, 2688, 1856), Q4_0),
      Tensor("ffn_up_shexp.weight", Seq(3712, 2688), Q8_0), Tensor("ffn_down_shexp.weight", Seq(2688, 3712), Q8_0),
    )
    val tensors = globals ++ (0 until 52).flatMap { i =>
      val branch = if attention(i) then projections else if experts(i) then feed else mamba
      (Tensor("attn_norm.weight", Seq(2688)) +: branch).map(t => t.copy(name = s"blk.$i.${t.name}"))
    }
    val directory = bytes(metadata, tensors, header = true)
    withFile { path =>
      Files.write(path, directory)
      Using.resource(new RandomAccessFile(path.toFile, "rw"))(_.setLength(directory.length + 18890195712L))
    }(run)
