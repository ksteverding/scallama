package scallama.model

import java.io.RandomAccessFile
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.MadeUpGguf.{Meta, Tensor, bytes}
import scallama.gguf.GgmlType.{BF16, F32, Q4_0, Q4_K, Q5_0, Q8_0}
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
  def header[A](run: GgufFile => A): A = directory(fromStore = false)(run)

  /** The store file has one extra block. Its attention and experts predict another token. */
  def store[A](run: GgufFile => A): A = directory(fromStore = true)(run)

  private val StoreHeaderBytes = 7896320L
  private val StoreDataBytes = 25430738944L - StoreHeaderBytes

  /** Keep the vocabulary and template when the original GGUF header is available. */
  def storeHeader[A](path: Path)(run: GgufFile => A): A =
    require(Files.size(path) == StoreHeaderBytes, s"expected the first $StoreHeaderBytes bytes of the Lightning store file")
    sparse(Files.readAllBytes(path), StoreDataBytes)(run)

  private val storeSettings = Seq(
    "general.type" -> Meta.Str("model"), "general.name" -> Meta.Str("Ga_Nvidia_Nemotron_3_5_Nano_Bf16_07292026_Vv0.1"),
    "general.size_label" -> Meta.Str("128x2.5B"), "general.quantization_version" -> Meta.Num(2), "general.file_type" -> Meta.Num(15),
    "general.sampling.top_p" -> Meta.Real(0.95f), "general.sampling.temp" -> Meta.Real(1f),
    "nemotron_h_moe.nextn_predict_layers" -> Meta.Num(1),
    "tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.pre" -> Meta.Str("pixtral"),
    "tokenizer.ggml.bos_token_id" -> Meta.Num(1), "tokenizer.ggml.eos_token_id" -> Meta.Num(11),
    "tokenizer.ggml.unknown_token_id" -> Meta.Num(0), "tokenizer.ggml.padding_token_id" -> Meta.Num(11),
    "tokenizer.ggml.add_bos_token" -> Meta.Bool(false), "tokenizer.ggml.add_eos_token" -> Meta.Bool(false),
  )

  private def directory[A](fromStore: Boolean)(run: GgufFile => A): A =
    val count = if fromStore then 53 else 52
    val attention = Set(5, 12, 19, 26, 33, 42, 52)
    val experts = Set(1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51, 52)
    val settings = Seq(
      "block_count" -> Meta.Num(count), "context_length" -> Meta.Num(if fromStore then 1048576 else 262144), "embedding_length" -> Meta.Num(2688),
      "vocab_size" -> Meta.Num(131072), "feed_forward_length" -> Meta.Ints(Seq.tabulate(count)(i => if experts(i) then 1856 else 0)),
      "attention.head_count" -> Meta.Num(32), "attention.head_count_kv" -> Meta.Ints(Seq.tabulate(count)(i => if attention(i) then 2 else 0)),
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
    val input = if fromStore then Q5_0 else Q8_0
    val output = if fromStore then Q4_K else Q8_0
    val globals = Seq(Tensor("token_embd.weight", Seq(131072, 2688), input), Tensor("output_norm.weight", Seq(2688)),
      Tensor("output.weight", Seq(131072, 2688), Q8_0))
    val mamba = Seq(
      Tensor("ssm_in.weight", Seq(10304, 2688), input), Tensor("ssm_out.weight", Seq(2688, 4096), output),
      Tensor("ssm_conv1d.weight", Seq(6144, 4)), Tensor("ssm_conv1d.bias", Seq(6144)), Tensor("ssm_dt.bias", Seq(64)),
      Tensor("ssm_a", Seq(64, 1)), Tensor("ssm_d", Seq(64, 1)), Tensor("ssm_norm.weight", Seq(8, 512)),
    )
    def projections(i: Int) = Seq(
      Tensor("attn_q.weight", Seq(4096, 2688), input), Tensor("attn_k.weight", Seq(256, 2688), input),
      Tensor("attn_v.weight", Seq(256, 2688), if Set(19, 42, 52)(i) then Q8_0 else input),
      Tensor("attn_output.weight", Seq(2688, 4096), output),
    )
    val eightBitDown = Set(1, 3, 8, 17, 20, 29, 38, 47, 49, 51, 52)
    def feed(i: Int) =
      val down = if eightBitDown(i) then Q8_0 else input
      Seq(
        Tensor("ffn_gate_inp.weight", Seq(128, 2688), if i == 52 then BF16 else F32), Tensor("exp_probs_b.bias", Seq(128)),
        Tensor("ffn_up_exps.weight", Seq(128, 1856, 2688), if fromStore then input else Q4_0),
        Tensor("ffn_down_exps.weight", Seq(128, 2688, 1856), if fromStore then down else Q4_0),
        Tensor("ffn_up_shexp.weight", Seq(3712, 2688), input), Tensor("ffn_down_shexp.weight", Seq(2688, 3712), down),
      )
    val prediction = Seq(
      Tensor("nextn.eh_proj.weight", Seq(2688, 5376), Q4_K), Tensor("nextn.enorm.weight", Seq(2688)),
      Tensor("nextn.hnorm.weight", Seq(2688)), Tensor("nextn.shared_head_norm.weight", Seq(2688)),
      Tensor("post_attention_norm.weight", Seq(2688)),
    )
    def ordered(group: Seq[Tensor]) = if fromStore then group.sortBy(_.name) else group
    val tensors = ordered(globals) ++ (0 until count).flatMap { i =>
      val branch = if i == 52 then projections(i) ++ feed(i) ++ prediction
        else if attention(i) then projections(i) else if experts(i) then feed(i) else mamba
      ordered(Tensor("attn_norm.weight", Seq(2688)) +: branch).map(t => t.copy(name = s"blk.$i.${t.name}"))
    }
    val fields = if fromStore then metadata ++ storeSettings else metadata
    sparse(bytes(fields, tensors, header = true), if fromStore then StoreDataBytes else 18890195712L)(run)

  private def sparse[A](directory: Array[Byte], dataBytes: Long)(run: GgufFile => A): A =
    withFile { path =>
      Files.write(path, directory)
      Using.resource(new RandomAccessFile(path.toFile, "rw"))(_.setLength(directory.length + dataBytes))
    }(run)
