package scallama.model

import scallama.gguf.GgufFile

/** YaRN ([Peng et al.](https://arxiv.org/abs/2309.00071)) extends the context a model was
  * first trained in. A rotary pair that rotates often within `originalContext` keeps its
  * frequency. A pair that hardly rotates is slowed by `factor`. Between them, the frequency
  * is mixed linearly over the index of the pair: from the pair that rotates `betaFast` times
  * to the pair that rotates `betaSlow` times. One set of frequencies applies to every position.
  *
  * @param attention     the factor from the file that multiplies the concentration
  * @param logMultiplier the share of the growth with `factor` that is taken out of the
  *                      concentration again; at one, none of the growth is left in the concentration
  * @param wholePairs    whether the ends of the ramp are widened to whole pairs, as
  *                      transformers, vLLM and llama.cpp do; GPT-OSS uses them as they fall
  */
final case class Yarn(factor: Float, originalContext: Int, betaFast: Float = 32f, betaSlow: Float = 1f,
    attention: Float = 1f, logMultiplier: Float = 0f, wholePairs: Boolean = false):
  require(factor >= 1 && factor.isFinite && originalContext > 0, "invalid YaRN scale or original context")
  require(betaSlow > 0 && betaFast > betaSlow && betaFast.isFinite, s"YaRN needs beta_fast above beta_slow above zero, got $betaFast and $betaSlow")
  require(attention > 0 && attention.isFinite && logMultiplier >= 0 && logMultiplier.isFinite, s"invalid YaRN attn_factor $attention or yarn_log_multiplier $logMultiplier")

  /** The value by which each rotated component of a query and of a key is multiplied. */
  val concentration: Double =
    def grown(share: Double) = 1 + 0.1 * share * Math.log(factor)
    attention * grown(1) / grown(logMultiplier)

  private[model] def frequency(unscaled: Double, pair: Int, width: Int, base: Float): Double =
    def boundary(turns: Float) = width * Math.log(originalContext / (2 * Math.PI * turns)) / (2 * Math.log(base))
    val fast = if wholePairs then Math.floor(boundary(betaFast)).max(0) else boundary(betaFast)
    val slow = if wholePairs then Math.ceil(boundary(betaSlow)).min(width - 1) else boundary(betaSlow)
    // The divisor's minimum is the same as in the implementations named above.
    val mix = Math.clamp((pair - fast) / (slow - fast).max(0.001), 0.0, 1.0)
    unscaled * (1 - mix + mix / factor)

object Yarn:
  /** The YaRN settings a file asks for. Returns none when the file's factor is one, because
    * then nothing changes. GPT-OSS gets its settings at any factor.
    *
    * The keys are read as llama.cpp reads them, and missing keys get the same defaults, except
    * for `original_context_length`. llama.cpp puts the extended context in its place, which
    * is a guess; here a file without it is refused. The factor on attention differs between
    * implementations: llama.cpp multiplies `rope.scaling.attn_factor` with what follows from
    * `factor`, and does not apply `rope.scaling.yarn_attn_factor`, which its converter writes
    * for some models. The Mistral 3 files of the Ollama store use the names of the publisher's
    * own configuration (`beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`), which are read too.
    *
    * @param windows whether some layers see only a window. Outside GPT-OSS, such layers are
    *                not extended, and the attention scale is one value for all layers here.
    */
  private[model] def fromGguf(g: GgufFile, arch: Architecture, headDim: Int, windows: Boolean): Option[Yarn] =
    def key(name: String)             = s"${arch.id}.rope.scaling.$name"
    def number(name: String): Option[Float] = g.get[Float](key(name))
    val gptOss = arch == Architecture.GptOss
    Option.when(g.get[String](key("type")).contains("yarn") && (gptOss || number("factor").exists(_ != 1f))) {
      require(!arch.textEncoder && (gptOss || !windows), s"position scaling of type yarn is not supported for a ${arch.id} model that is a text encoder or has windowed layers")
      require(g.get[Int](s"${arch.id}.rope.dimension_count").forall(_ == headDim), "position scaling of type yarn is supported only where the whole head turns")
      require(number("yarn_ext_factor").forall(_ == 1f), s"${key("yarn_ext_factor")} is not supported")
      require(number("mscale").forall(_ == 1f), s"${key("mscale")} is supported only at 1")
      Yarn(
        factor = g[Float](key("factor")),
        originalContext = g[Int](key("original_context_length")),
        betaFast = number("yarn_beta_fast").orElse(number("beta_fast")).getOrElse(32f),
        betaSlow = number("yarn_beta_slow").orElse(number("beta_slow")).getOrElse(1f),
        attention = number("attn_factor").getOrElse(1f),
        logMultiplier = number("yarn_log_multiplier").orElse(number("mscale_all_dim")).getOrElse(0f),
        wholePairs = !gptOss,
      )
    }
