package scallama.model

import scallama.backend.AttentionTemperature
import scallama.gguf.GgufFile

/** What the files of Mistral 3 have of their own. */
private[model] object Mistral3Config:
  /** The files name the position-dependent query scale in either of two ways. */
  def queryTemperature(g: GgufFile, yarn: Option[Yarn], causal: Boolean): Option[AttentionTemperature] =
    require(causal,
      "this is a mistral3 model with attention.causal=false (an embedding, rerank or decision model), and the engine does not run it: it runs causal mistral3 text models.")
    val id = Architecture.Mistral3.id
    val temperature = g.get[Float](s"$id.attention.temperature_scale")
    val scalingBeta = g.get[Float](s"$id.rope.scaling_beta")
    require(temperature.isEmpty || scalingBeta.isEmpty || temperature == scalingBeta,
      s"$id.attention.temperature_scale is $temperature and $id.rope.scaling_beta is $scalingBeta, where the two names of the query scale must agree")
    temperature.orElse(scalingBeta).filter(_ != 0f).map { scale =>
      val original = yarn.map(_.originalContext).getOrElse(throw IllegalArgumentException(
        s"$id.attention.temperature_scale or $id.rope.scaling_beta needs $id.rope.scaling.original_context_length with YaRN scaling"))
      AttentionTemperature(scale, original)
    }
