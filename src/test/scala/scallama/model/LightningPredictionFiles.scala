package scallama.model

import scala.util.Random
import scallama.ExpertFixture
import scallama.MadeUpGguf.{Meta, Tensor, meta, withFile}
import scallama.gguf.{Dequant, GgufFile}

/** The tiny F32 model with a prediction block that uses block 5's attention and block 6's experts. */
private[scallama] object LightningPredictionFiles:
  private[scallama] val (metadata, tensors) = LightningFiles.tiny { file =>
    val prefix = "nemotron_h_moe."
    def extend(key: String, value: Int) =
      (prefix + key) -> Meta.Ints(file[IArray[Int]](prefix + key).toSeq :+ value)
    val fields = file.metadata.map((k, v) => k -> meta(v)) ++ Map(
      prefix + "block_count" -> Meta.Num(8), prefix + "nextn_predict_layers" -> Meta.Num(1),
      extend("attention.head_count_kv", 2), extend("feed_forward_length", 16),
    )
    val target = file.tensors.valuesIterator.flatMap(ExpertFixture.stored).toVector
    def copyBlock(i: Int) =
      val from = s"blk.$i."
      target.collect {
        case t if t.name.startsWith(from) && t.name != from + "attn_norm.weight" =>
          t.copy(name = "blk.7." + t.name.stripPrefix(from))
      }
    (fields, target ++ copyBlock(5) ++ copyBlock(6) ++ prediction(file[Int](prefix + "embedding_length")))
  }

  private def prediction(dim: Int): Seq[Tensor] =
    val random = Random(37)
    val gains = Seq("attn_norm", "post_attention_norm", "nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm")
      .map(name => Tensor(s"blk.7.$name.weight", Seq(dim), f32 = Seq.fill(dim)(0.75f + 0.5f * random.nextFloat())))
    // Different scales make it easy to spot a swap of the embedding and hidden state.
    val projection = Seq.fill(dim) {
      Seq.fill(dim)(0.15f * random.nextGaussian().toFloat) ++ Seq.fill(dim)(0.05f * random.nextGaussian().toFloat)
    }.flatten
    gains :+ Tensor("blk.7.nextn.eh_proj.weight", Seq(dim, 2 * dim), f32 = projection)

  def tiny[A](run: GgufFile => A): A = withFile(metadata.toSeq, tensors)(run)

  /** The same model with a prediction block that is often right. Where the embeddings are `large`
    * times as large, the next token follows mostly from the last one, and the block hands that
    * embedding on.
    */
  def guessing[A](large: Float)(run: GgufFile => A): A =
    val embeddings = LightningFiles.tiny(file => Dequant.all(file.tensor("token_embd.weight")).toSeq)
    val adapted = tensors.map {
      case t if t.name == "token_embd.weight" => t.copy(f32 = embeddings.map(_ * large), raw = Nil)
      case t if t.name == "blk.7.nextn.eh_proj.weight" =>
        val both = t.dims.last
        t.copy(f32 = t.f32.zipWithIndex.map((v, i) => if i % both == i / both then large else v))
      case t => t
    }
    withFile(metadata.toSeq, adapted)(run)
