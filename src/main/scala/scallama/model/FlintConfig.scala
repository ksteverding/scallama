package scallama.model

import scallama.backend.{ExpertGating, ExpertRouting}
import scallama.gguf.{GgufFile, MetaReader}

/** What a Flint 1.1 file says beyond the common settings (`ModelConfig.fromGguf`): the number
  * of dense leading blocks, the width and count of the shared expert, how the router turns
  * scores into shares, and the per-layer sliding-window and rotary patterns.
  *
  * The header names `expert_shared_count = 2`, while `flint.cpp` reads that key into
  * `hparams.n_expert_shared` and its graph and tensor layout use one shared expert of
  * `expert_shared_feed_forward_length` (1024) per expert layer; the engine keeps the count
  * for validation and runs one shared expert as the reference graph does.
  */
private[model] final case class FlintConfig(
    leadingDense: Int,
    sharedWidth: Int,
    sharedCount: Int,
    routing: ExpertRouting,
    window: Int,
    windowPattern: IArray[Boolean],
    ropePattern: IArray[Boolean],
)

private[model] object FlintConfig:
  def apply(g: GgufFile, layers: Int): FlintConfig =
    val family = Architecture.Flint.id
    def required[A: MetaReader](name: String): A = g[A](s"$family.$name")

    val leadingDense = required[Int]("leading_dense_block_count")
    require(leadingDense >= 0 && leadingDense <= layers,
      s"$family.leading_dense_block_count is $leadingDense, where the model has $layers layers")

    val sharedWidth = required[Int]("expert_shared_feed_forward_length")
    require(sharedWidth > 0, s"$family.expert_shared_feed_forward_length is $sharedWidth, where the shared expert needs a positive width")

    val sharedCount = required[Int]("expert_shared_count")
    require(sharedCount > 0, s"$family.expert_shared_count is $sharedCount, where it must be positive")

    val gatingCode = required[Int]("expert_gating_func")
    val gating = ExpertGating.parse(gatingCode).getOrElse {
      throw IllegalArgumentException(s"$family.expert_gating_func is $gatingCode, where the engine reads ${ExpertGating.values.map(_.code).mkString(" or ")}")
    }
    val normalize = required[Boolean]("expert_weights_norm")
    // Optional in a reference implementation, where a file without it scales the shares by nothing.
    val scale = g.get[Float](s"$family.expert_weights_scale").getOrElse(1f)
    require(scale.isFinite && scale > 0f, s"$family.expert_weights_scale is $scale, where it must be finite and positive")
    require(gating != ExpertGating.Softmax || normalize,
      s"$family.expert_gating_func $gatingCode with $family.expert_weights_norm = false is unsupported: the reference does not define unnormalized softmax expert weights")

    val window = required[Int]("attention.sliding_window")
    require(window > 0, s"$family.attention.sliding_window is $window, where the window must be positive")

    def pattern(name: String): IArray[Boolean] =
      val values = required[IArray[Int]](name)
      require(values.length == layers, s"$family.$name has ${values.length} entries, where the model has $layers layers")
      require(values.forall(v => v == 0 || v == 1), s"$family.$name has an entry other than false (0) or true (1)")
      values.map(_ != 0)

    val windowPattern = pattern("attention.sliding_window_pattern")
    val ropePattern   = pattern("attention.rope_pattern")
    FlintConfig(leadingDense, sharedWidth, sharedCount, ExpertRouting(gating, normalize, scale), window, windowPattern, ropePattern)
