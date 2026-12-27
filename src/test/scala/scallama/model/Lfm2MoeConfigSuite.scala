package scallama.model

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{ExpertGating, ExpertRouting}
import scallama.gguf.{GgmlType, GgufError}
import scala.util.{Failure, Success, Try}

/** Small headers and tensor directories for checking what the loader refuses, before any
  * weights are placed. Lfm2MoePassSuite exercises full files.
  */
class Lfm2MoeConfigSuite extends munit.FunSuite:
  private val metadata = MadeUpGguf.decoderMetadata("lfm2moe", 4, 4,
    "lfm2moe.attention.head_count_kv" -> Meta.Ints(Seq(0, 1, 0, 1)),
    "lfm2moe.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f),
    "lfm2moe.rope.freq_base" -> Meta.Real(10000f),
    "lfm2moe.shortconv.l_cache" -> Meta.Num(3),
    "lfm2moe.leading_dense_block_count" -> Meta.Num(2),
    "lfm2moe.expert_count" -> Meta.Num(3),
    "lfm2moe.expert_used_count" -> Meta.Num(2),
    "lfm2moe.expert_feed_forward_length" -> Meta.Num(6),
    "lfm2moe.expert_gating_func" -> Meta.Num(2))

  private val tensors = Seq(Tensor("token_embd.weight", Seq(8, 4))) ++ (0 until 4).flatMap { layer =>
    def weight(name: String, dims: Int*) = Tensor(s"blk.$layer.$name.weight", dims)
    val feed =
      if layer < 2 then Seq(weight("ffn_gate", 8, 4), weight("ffn_up", 8, 4), weight("ffn_down", 4, 8))
      else Seq(weight("ffn_gate_inp", 3, 4), weight("ffn_gate_exps", 3, 6, 4), weight("ffn_up_exps", 3, 6, 4),
        weight("ffn_down_exps", 3, 4, 6), Tensor(s"blk.$layer.exp_probs_b.bias", Seq(3)))
    weight("attn_norm", 4) +: feed
  }

  private def refused(name: String, header: Seq[(String, Meta)] = metadata, directory: Seq[Tensor] = tensors): Unit =
    MadeUpGguf.withFile(header, directory) { file =>
      Try(ModelConfig.fromGguf(file)) match
        case Failure(error: GgufError) => assert(error.getMessage.contains(name), clues(name, error.getMessage))
        case Failure(error: IllegalArgumentException) => assert(error.getMessage.contains(name), clues(name, error.getMessage))
        case Failure(error) => throw error
        case Success(_) => fail(s"accepted an invalid $name")
    }

  private def changed(key: String, value: Meta) = metadata.filterNot(_._1 == key) :+ (key -> value)

  test("the header may omit the unit scale and the normalization flag"):
    val explicit = metadata ++ Seq("lfm2moe.expert_weights_scale" -> Meta.Real(1f), "lfm2moe.expert_weights_norm" -> Meta.Bool(true))
    for header <- Seq(metadata, explicit) do
      MadeUpGguf.withFile(header, tensors) { file =>
        val model = ModelConfig.fromGguf(file)
        assertEquals((model.leadingDense, model.ffnDim), (2, 8))
        assertEquals(model.experts, Some(ExpertShape(3, 2, 6)))
        assertEquals(model.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 1f))
      }

  test("a missing setting is refused by its name"):
    for (key, _) <- metadata if key.startsWith("lfm2moe.") do
      refused(key, metadata.filterNot(_._1 == key))

  test("only normalized sigmoid shares with a finite positive scale are supported"):
    val unsupported = Seq(
      "expert_gating_func" -> Meta.Num(1), "expert_gating_func" -> Meta.Num(3),
      "expert_weights_norm" -> Meta.Bool(false), "expert_weights_norm" -> Meta.Num(0),
      "expert_weights_scale" -> Meta.Num(1), "expert_weights_scale" -> Meta.Real(0f),
      "expert_weights_scale" -> Meta.Real(-1f), "expert_weights_scale" -> Meta.Real(Float.NaN),
      "expert_weights_scale" -> Meta.Real(Float.PositiveInfinity))
    for (setting, value) <- unsupported do
      val key = s"lfm2moe.$setting"
      refused(key, changed(key, value))

  test("the model needs both dense and routed blocks and valid widths and counts"):
    val invalid = Seq(
      "leading_dense_block_count" -> -1, "leading_dense_block_count" -> 0, "leading_dense_block_count" -> 4,
      "feed_forward_length" -> 0, "expert_feed_forward_length" -> 0, "embedding_length" -> 0,
      "expert_count" -> 0, "expert_used_count" -> 0, "expert_used_count" -> 4,
      "expert_shared_count" -> 1, "expert_shared_feed_forward_length" -> 5,
      "shortconv.l_cache" -> 0, "attention.key_length" -> 3, "attention.value_length" -> 1, "rope.dimension_count" -> 1)
    for (setting, value) <- invalid do
      val key = s"lfm2moe.$setting"
      refused(key, changed(key, Meta.Num(value)))
    val kv = "lfm2moe.attention.head_count_kv"
    for counts <- Seq(Seq(0, 1), Seq(0, 0, 0, 0), Seq(1, 1, 1, 1)) do refused(kv, changed(kv, Meta.Ints(counts)))

  test("the first router follows the last dense layer"):
    val key = "lfm2moe.leading_dense_block_count"
    refused("blk.1.ffn_gate_inp.weight", changed(key, Meta.Num(1)))
    refused("blk.2.ffn_gate_inp.weight", changed(key, Meta.Num(3)))

  test("the header sets the dense width even when all three dense matrices agree on a smaller one"):
    val narrowed = tensors.map { t =>
      if t.name.startsWith("blk.1.ffn_") then t.copy(dims = t.dims.map(d => if d == 8 then 6 else d))
      else t
    }
    refused("blk.1.ffn_gate.weight", directory = narrowed)

  test("incorrect router and expert dimensions and fused projections are refused by tensor name"):
    for key <- Seq("ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps") do
      val name = s"blk.3.$key.weight"
      refused(name, directory = tensors.map(t => if t.name == name then t.copy(dims = t.dims.updated(0, 2)) else t))
    val fused = Tensor("blk.3.ffn_gate_up_exps.weight", Seq(3, 12, 4))
    refused(fused.name, directory = tensors :+ fused)

  test("a selection bias belongs to each routed layer and only those layers"):
    val name = "blk.3.exp_probs_b.bias"
    val missing = tensors.filterNot(_.name == name)
    refused(name, directory = missing)
    refused(name, directory = missing :+ Tensor(name, Seq(4)))
    refused(name, directory = missing :+ Tensor(name, Seq(3), GgmlType.F16))
    for other <- Seq("blk.3.ffn_exp_probs_b.bias", "blk.3.exp_probs_b", "blk.3.exp_probs_b.weight",
        "blk.3.exp_probs_b_vl.bias", "blk.1.exp_probs_b.bias", "blk.03.exp_probs_b.bias", "blk.4.exp_probs_b.bias") do
      refused(other, directory = tensors :+ Tensor(other, Seq(3)))

  test("a projection bias cannot be silently dropped or treated as the selection bias"):
    for name <- Seq("blk.0.shortconv.in_proj", "blk.0.ffn_gate", "blk.2.ffn_gate_inp", "blk.3.ffn_up_exps") do
      val extra = Tensor(name + ".bias", Seq(3))
      refused(extra.name, directory = tensors :+ extra)
