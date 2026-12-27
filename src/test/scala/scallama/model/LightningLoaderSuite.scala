package scallama.model

import scallama.MadeUpGguf.{Meta, Tensor, meta, withFile}
import scallama.backend.{ExpertGating, ExpertRouting, MemorySize}
import scallama.gguf.GgmlType.{F16, F32, Q4_0, Q8_0}

class LightningLoaderSuite extends munit.FunSuite:
  import LightningBlock.*

  test("the tiny model puts attention directly after Mamba and gives experts neither state nor KV") {
    LightningFiles.tiny { file =>
      val c = ModelConfig.fromGguf(file)
      val l = c.lightning.get
      assertEquals(c.architecture, Architecture.NemotronHMoe)
      assertEquals(l.blocks.toSeq, Seq(Mamba(0), Experts, Mamba(1), Experts, Mamba(2), Attention, Experts))
      assertEquals(c.kvWidths.toSeq, Seq(0, 0, 0, 0, 0, 16, 0))
      assertEquals(c.recurrent.toSeq, Seq(true, false, true, false, true, false, false))
      assertEquals(c.memory, Some(MemorySize(256, 288)))
      assertEquals(l.mamba.projected, 136)
      assertEquals(c.experts, Some(ExpertShape(8, 6, 16)))
      assertEquals(c.sharedExpertWidth, Some(32))
      assertEquals(c.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 2.5f))
    }
  }

  test("the 401-tensor layout keeps all 52 blocks and the nine-block gap before attention at 42") {
    LightningFiles.header { file =>
      val directory = file.storedTensors.values
      assertEquals(directory.size, 401)
      assertEquals(directory.groupMapReduce(_.tpe)(_ => 1)(_ + _), Map(F32 -> 237, Q8_0 -> 118, Q4_0 -> 46))
      assertEquals(directory.iterator.map(_.data.byteSize()).sum, 18890195712L)
      val c = ModelConfig.fromGguf(file)
      val l = c.lightning.get
      assertEquals(c.layers, 52)
      assertEquals(c.trainedContext, 262144)
      assertEquals(c.vocabSize, 131072)
      assertEquals(c.dim, 2688)
      assertEquals(c.qDim, 4096)
      assertEquals(c.kvDim, 256)
      assertEquals(c.attentionScale, (1.0 / Math.sqrt(128)).toFloat)
      assert(c.attention.forall(a => a.rotated.contains(0) && a.frequencies(None, None).forall(_ == 0.0)))
      val kv = c.kvWidths
      assertEquals(kv.indices.filter(kv(_) > 0), IndexedSeq(5, 12, 19, 26, 33, 42))
      assertEquals(c.recurrent.indices.filter(c.recurrent(_)),
        IndexedSeq(0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50))
      assertEquals(l.blocks.toSeq.collect { case Mamba(slot) => slot }.toList, (0 until 23).toList)
      assertEquals(l.blocks.count(_ == Experts), 23)
      assertEquals(l.mamba.headDim, 64)
      assertEquals(l.mamba.projected, 10304)
      assertEquals(c.memory, Some(MemorySize(524288, 18432)))
      assertEquals(c.experts, Some(ExpertShape(128, 6, 1856)))
      assertEquals(c.sharedExpertWidth, Some(3712))
    }
  }

  private val prefix = "nemotron_h_moe."
  private val (metadata, tensors) = LightningFiles.tiny { file =>
    val settings = file.metadata.map((name, value) => name -> meta(value))
    val directory = file.tensors.valuesIterator.map(t => Tensor(t.name, t.shape.toIndexedSeq)).toVector
    (settings, directory)
  }

  private def refuses(name: String, fields: Map[String, Meta] = metadata, directory: Seq[Tensor] = tensors): Unit =
    withFile(fields.toSeq, directory) { file =>
      val error = intercept[RuntimeException](ModelConfig.fromGguf(file))
      assert(error.getMessage.contains(name), s"expected $name in ${error.getMessage}")
    }

  test("both block lists are required arrays of the declared length") {
    for name <- Seq("attention.head_count_kv", "feed_forward_length") do
      val key = prefix + name
      refuses(key, metadata.removed(key))
      for value <- Seq(Meta.Num(0), Meta.Ints(Seq.fill(6)(0)), Meta.Ints(Seq.fill(8)(0))) do
        refuses(key, metadata.updated(key, value))
    refuses("block_count", metadata.updated(prefix + "block_count", Meta.Num(Int.MaxValue)))
  }

  test("each pair must select exactly the branch stored in that block") {
    val kv = prefix + "attention.head_count_kv"
    val ffn = prefix + "feed_forward_length"
    for count <- Seq(-1, 2, 3) do refuses("blk.1", metadata.updated(kv, Meta.Ints(Seq(0, count, 0, 0, 0, 2, 0))))
    for width <- Seq(-1, 0, 15) do refuses("blk.1", metadata.updated(ffn, Meta.Ints(Seq(0, width, 0, 16, 0, 0, 16))))
    refuses("blk.5", metadata.updated(kv, Meta.Ints(Seq.fill(7)(0))))
  }

  test("even matching tensors cannot stand in for a missing kind of block") {
    for (kind, keep) <- Seq("Mamba" -> Seq(1, 5), "attention" -> Seq(0, 1), "expert" -> Seq(0, 5)) do
      val fields = metadata ++ Map(
        prefix + "block_count" -> Meta.Num(keep.size),
        prefix + "attention.head_count_kv" -> Meta.Ints(keep.map(i => if i == 5 then 2 else 0)),
        prefix + "feed_forward_length" -> Meta.Ints(keep.map(i => if i == 1 then 16 else 0)),
      )
      val directory = tensors.filterNot(_.name.startsWith("blk.")) ++ keep.zipWithIndex.flatMap { (old, i) =>
        val from = s"blk.$old."
        tensors.filter(_.name.startsWith(from)).map(t => t.copy(name = s"blk.$i." + t.name.stripPrefix(from)))
      }
      refuses(kind, fields, directory)
  }

  test("contradictory or unsupported model parameters are named") {
    for (field, value) <- Seq(
      "nextn_predict_layers" -> Meta.Num(1), "moe_latent_size" -> Meta.Num(16), "attention.causal" -> Meta.Bool(false),
      "attention.value_length" -> Meta.Num(6), "attention.sliding_window" -> Meta.Num(8),
      "attention.layer_norm_rms_epsilon" -> Meta.Real(Math.nextUp(1e-5f)), "attention.layer_norm_epsilon" -> Meta.Real(0f),
      "ssm.time_step_rank" -> Meta.Num(3), "ssm.group_count" -> Meta.Num(5), "ssm.conv_kernel" -> Meta.Num(3),
      "expert_group_count" -> Meta.Num(2), "expert_group_used_count" -> Meta.Num(2), "expert_shared_count" -> Meta.Num(2),
      "expert_used_count" -> Meta.Num(5), "expert_gating_func" -> Meta.Num(1),
      "expert_weights_norm" -> Meta.Bool(false), "expert_weights_scale" -> Meta.Real64(Math.nextUp(2.5)),
      "expert_weights_floor" -> Meta.Real(0f), "vocab_size" -> Meta.Num(63),
    ) do refuses(field, metadata.updated(prefix + field, value))
  }

  test("the alternate norm epsilon is used when the RMS field is absent") {
    withFile(metadata.removed(prefix + "attention.layer_norm_rms_epsilon").toSeq, tensors) { file =>
      assertEquals(ModelConfig.fromGguf(file).normEps, 1e-5f)
    }
  }

  test("every required tensor must have the complete shape and storage type") {
    for (t, i) <- tensors.zipWithIndex do
      refuses(t.name, directory = tensors.patch(i, Nil, 1))
      refuses(t.name, directory = tensors.updated(i, t.copy(dims = 1 +: t.dims)))
      refuses(t.name, directory = tensors.updated(i, t.copy(tpe = F16)))
  }

  test("an added gate, bias, predictor or alternate suffix is rejected by name") {
    for name <- Seq("blk.0.ssm_a.weight", "blk.0.ssm_d.weight", "blk.0.ssm_in.bias", "blk.0.ssm_out.bias",
      "blk.1.ffn_gate_exps.weight", "blk.1.ffn_gate_shexp.weight", "blk.1.ffn_gate_inp.bias", "blk.1.ffn_norm.weight",
      "blk.5.attn_q.bias", "blk.5.attn_q_norm.weight", "blk.7.nextn.eh_proj.weight", "v.blk.0.attn_norm.weight")
    do refuses(name, directory = tensors :+ Tensor(name, Seq(1)))
  }

  test("a non-finite correction cannot participate in ranking") {
    val name = "blk.1.exp_probs_b.bias"
    refuses(name, directory = tensors.map(t => if t.name == name then t.copy(f32 = Seq.fill(8)(Float.NaN)) else t))
  }
