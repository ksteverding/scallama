package scallama.model

import scala.util.Random
import scallama.{ExpertFixture, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.GgufFile

/** Small Gemma 4 layers with their own inputs. The last two borrow keys and values from
  * earlier layers, one with a sliding window and one with full attention.
  */
private[model] object GemmaLensFixture:
  def withFile(run: GgufFile => Unit): Unit =
    SlidingWindowFixture.modelFile(17, attentionShape = Some(2 -> 32)) { base =>
      val config = ModelConfig.fromGguf(base)
      val width = 8
      val total = config.layers * width
      val metadata = base.metadata.toSeq.map((key, value) => key -> MadeUpGguf.meta(value)) ++ Seq(
        "gemma4.embedding_length_per_layer_input" -> Meta.Num(width),
        "gemma4.final_logit_softcapping" -> Meta.Real(30f),
      )
      val random = Random(41)
      def matrix(name: String, rows: Int, cols: Int): Tensor =
        Tensor(name, Seq(rows, cols), f32 = Seq.fill(rows * cols)((random.nextGaussian() * 0.2).toFloat))
      def norm(name: String, size: Int): Tensor = Tensor(name, Seq(size), f32 = Seq.fill(size)(1f))
      val inputs = Seq(
        matrix("per_layer_token_embd.weight", config.vocabSize, total),
        matrix("per_layer_model_proj.weight", total, config.dim),
        norm("per_layer_proj_norm.weight", width),
      ) ++ (0 until config.layers).flatMap { l =>
        Seq(
          matrix(s"blk.$l.inp_gate.weight", width, config.dim),
          matrix(s"blk.$l.proj.weight", config.dim, width),
          norm(s"blk.$l.post_norm.weight", config.dim),
        )
      }
      MadeUpGguf.withFile(metadata, base.tensors.values.toSeq.flatMap(ExpertFixture.stored) ++ inputs)(run)
    }
