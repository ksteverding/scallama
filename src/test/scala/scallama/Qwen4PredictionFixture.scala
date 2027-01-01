package scallama

import java.nio.file.{Files, StandardCopyOption}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{Dequant, GgmlType, GgufFile}
import scala.util.Using

/** The small Qwen4 of the test resources with a prediction block, which is made from the model's own attention
  * layer. Its head is deliberately untrained: that exercises rejection and recurrent replay.
  */
private[scallama] object Qwen4PredictionFixture:
  def variant[A](overrides: Map[String, Meta] = Map.empty, dense: Boolean = false, experts: Option[GgmlType] = None)(run: GgufFile => A): A =
    val copy = Files.createTempFile("prediction", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/qwen4/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(copy)) { file =>
        val fields = file.metadata.map((k, v) => k -> MadeUpGguf.meta(v)) ++ Map(
          // Let the letter z end a turn so plain strings can exercise the prompt checkpoints.
          "tokenizer.ggml.eos_token_id" -> Meta.Num(25),
          "qwen4exp.attention.compress_ratios" -> Meta.Ints(Seq(0, 0, 0, 4, 4)),
          "qwen4exp.attention.recurrent_layers" -> Meta.Ints(Seq(1, 1, 1, 0, 0)),
          "qwen4exp.block_count" -> Meta.Num(5), "qwen4exp.nextn_predict_layers" -> Meta.Num(1))
        val base = file.tensors.valuesIterator.map(t => Tensor(t.name, t.shape.toIndexedSeq, f32 = Dequant.all(t).toIndexedSeq)).toVector
        val layer = base.filter(_.name.startsWith("blk.3.")).map(t => t.copy(name = t.name.replace("blk.3.", "blk.4."))).flatMap { t =>
          // A down matrix of this small model has no whole blocks to a row.
          experts.filter(_ => t.name.endsWith("ffn_gate_exps.weight") || t.name.endsWith("ffn_up_exps.weight"))
            .fold(Seq(t))(tpe => ExpertFixture.stored(ExpertFixture.quantized(t.name, IArray.from(t.dims), tpe, 23)))
        }
        val head = base.filter(_.name.startsWith("output_hc_")).map(t => t.copy(name = t.name.replace("output_hc_", "blk.4.nextn.hc_head_")))
        def gain(name: String, n: Int) = Tensor(s"blk.4.nextn.$name.weight", Seq(n), f32 = Seq.tabulate(n)(i => 1f + (i % 9) / 32f))
        val projection = Tensor("blk.4.nextn.eh_proj.weight", Seq(32, 64), f32 = Fixtures.randomVector(32 * 64, 19).toIndexedSeq)
        val tensors = base ++ layer ++ head ++ Seq(gain("enorm", 32), gain("hnorm", 128), projection)
        if dense then
          // Use the shared expert on its own as the entire feed-forward network.
          val plain = tensors.filterNot(t => t.name.contains("_exps.") || t.name.contains(".ffn_gate_inp"))
            .map(t => t.copy(name = t.name.replace("_shexp.", ".")))
          val metadata = fields.filterNot((key, _) => key.startsWith("qwen4exp.expert_")).updated("qwen4exp.feed_forward_length", Meta.Num(16))
          MadeUpGguf.withFile(metadata.toSeq, plain)(run)
        else MadeUpGguf.withFile((fields ++ overrides).toSeq, tensors)(run)
      }
    finally Files.deleteIfExists(copy): Unit
