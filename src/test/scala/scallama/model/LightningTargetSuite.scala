package scallama.model

import scala.util.Using
import scallama.MadeUpGguf.{Meta, Tensor, withFile}
import scallama.backend.CpuBackend
import scallama.gguf.{GgmlType, GgufFile}

class LightningTargetSuite extends munit.FunSuite:
  import LightningPredictionFiles.{metadata, tensors}

  private val count = "nemotron_h_moe.nextn_predict_layers"
  private val kv = "nemotron_h_moe.attention.head_count_kv"
  private val ffn = "nemotron_h_moe.feed_forward_length"
  private val tail = "blk.7."

  private def logits(file: GgufFile): IndexedSeq[Vector[Float]] =
    val tokens = Array(1, 7, 11, 23, 5, 41, 13, 7)
    Using.resource(CpuBackend()) { cpu =>
      val model = Transformer(cpu, file, maxBatch = tokens.length)
      Using.resource(model.newSession(64))(_.evalEach(tokens).map(_.toVector))
    }

  private lazy val original = LightningFiles.tiny(logits)

  test("the prediction block changes no target layer, KV width, recurrent state size or logit") {
    val target = LightningFiles.tiny(ModelConfig.fromGguf)
    LightningPredictionFiles.tiny { file =>
      assertEquals(file.storedTensors.keysIterator.count(_.startsWith(tail)), 16)
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.layers, 7)
      assertEquals(config.lightning.get.blocks.toSeq, target.lightning.get.blocks.toSeq)
      assertEquals(config.kvWidths.toSeq, target.kvWidths.toSeq)
      assertEquals(config.recurrent.toSeq, target.recurrent.toSeq)
      assertEquals(config.statePlanes(64), target.statePlanes(64))
      assertEquals(logits(file), original)
    }
  }

  private def refuses(fields: Map[String, Meta] = metadata, directory: Seq[Tensor] = tensors)(names: String*): Unit =
    withFile(fields.toSeq, directory) { file =>
      val error = intercept[RuntimeException](ModelConfig.fromGguf(file))
      assert(names.exists(name => error.getMessage.contains(name)), clues(names, error.getMessage))
    }

  test("the target checks its routing corrections and leaves the predictor's corrections unread") {
    def changed(block: Int) = tensors.map { t =>
      if t.name == s"blk.$block.exp_probs_b.bias" then Tensor(t.name, t.dims, f32 = Seq.fill(8)(Float.NaN)) else t
    }
    withFile(metadata.toSeq, changed(7))(file => assertEquals(logits(file), original))
    refuses(directory = changed(6))("blk.6.exp_probs_b.bias")
  }

  test("the prediction layer refuses a non-finite predictor correction and names its tensor") {
    val name = "blk.7.exp_probs_b.bias"
    val changed = tensors.map { t =>
      if t.name == name then Tensor(name, t.dims, f32 = Seq.fill(t.dims.product)(Float.NaN)) else t
    }
    withFile(metadata.toSeq, changed) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8, positions = 64)
        val error = intercept[RuntimeException](PredictionLayer[model.type](model, 64))
        assert(error.getMessage.contains(name), error.getMessage)
      }
    }
  }

  test("the prediction count must agree with the one trailing prediction block") {
    for n <- Seq(Int.MinValue, -1, 2, 8, Int.MaxValue) do refuses(metadata.updated(count, Meta.Num(n)))(count)
    refuses(metadata.updated(count, Meta.Bool(true)))(count)
    for fields <- Seq(metadata.removed(count), metadata.updated(count, Meta.Num(0))) do
      refuses(fields)(tail, count, "MTP")
  }

  test("both block lists include the predictor and only the predictor combines attention and experts") {
    for (name, last) <- Seq(kv -> 2, ffn -> 16) do
      val entries = metadata(name) match
        case Meta.Ints(values) => values
        case _ => fail(s"missing list $name")
      for wrong <- Seq(entries.init, entries :+ last) do refuses(metadata.updated(name, Meta.Ints(wrong)))(name)
      for wrong <- Seq(0, -1, last + 1) do
        refuses(metadata.updated(name, Meta.Ints(entries.init :+ wrong)))(name, tail, count)
      val other = if name == kv then 6 else 5
      refuses(metadata.updated(name, Meta.Ints(entries.updated(other, last))))(s"blk.$other")
  }

  test("all prediction tensors must be present in the final block with their expected shapes and types") {
    for (t, i) <- tensors.zipWithIndex if t.name.startsWith(tail) do
      refuses(directory = tensors.patch(i, Nil, 1))(t.name, count, "MTP")
      val wrong = if t.name.endsWith("eh_proj.weight") then t.dims.reverse else 1 +: t.dims
      refuses(directory = tensors.updated(i, t.copy(dims = wrong)))(t.name)
      if Seq("norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias").exists(t.name.endsWith) then
        refuses(directory = tensors.updated(i, Tensor(t.name, t.dims, GgmlType.F16)))(t.name)
      else
        val half = tensors.updated(i, Tensor(t.name, t.dims, GgmlType.F16))
        withFile(metadata.toSeq, half)(file => assertEquals(ModelConfig.fromGguf(file).layers, 7))
        val unaligned = tensors.updated(i, Tensor(t.name, t.dims, GgmlType.Q4_K))
        val error = intercept[RuntimeException](withFile(metadata.toSeq, unaligned)(ModelConfig.fromGguf))
        assert(error.getMessage.contains(t.name), error.getMessage)
  }

  test("neither the target nor the predictor can hide extra or misplaced tensors") {
    for name <- Seq("blk.5.attn_q.bias", "blk.6.nextn.hnorm.weight", "blk.7.extra.weight", "blk.7.nextn.extra.weight",
        "blk.8.nextn.enorm.weight") do
      refuses(directory = tensors :+ Tensor(name, Seq(24)))(name, count, "MTP")
    val misplaced = tensors.map(t => if t.name == "blk.7.nextn.enorm.weight" then t.copy(name = "blk.5.nextn.enorm.weight") else t)
    refuses(directory = misplaced)("nextn", "MTP")
    val target = "blk.6.ffn_up_exps.weight"
    refuses(directory = tensors.filterNot(_.name == target))(target)
  }
