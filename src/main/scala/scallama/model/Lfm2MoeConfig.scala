package scallama.model

import scallama.backend.{ExpertGating, ExpertRouting}
import scallama.gguf.{GgmlType, GgufFile, MetaReader}

/** LFM2.5 has one width for its leading dense blocks. The layers after them use a separate
  * width for the experts. They also use a bias for each expert when choosing among them.
  */
private[model] final case class Lfm2MoeConfig(leadingDense: Int, denseWidth: Int, routing: ExpertRouting)

private[model] object Lfm2MoeConfig:
  def choiceName(layer: Int): String = s"blk.$layer.exp_probs_b.bias"

  def apply(g: GgufFile, layers: Int, dim: Int, heads: Int, experts: ExpertShape): Lfm2MoeConfig =
    Reader(g, layers, dim, heads, experts).read()

  private final class Reader(g: GgufFile, layers: Int, dim: Int, heads: Int, experts: ExpertShape):
    private val family = Architecture.Lfm2Moe.id
    private def required[A: MetaReader](name: String): A = g[A](s"$family.$name")
    private def optional[A: MetaReader](name: String): Option[A] =
      Option.when(g.metadata.contains(s"$family.$name"))(required[A](name))

    def read(): Lfm2MoeConfig =
      val dense = required[Int]("leading_dense_block_count")
      require(dense > 0 && dense < layers,
        s"$family.leading_dense_block_count is $dense for $layers layers, where the model needs both dense and routed layers")
      val width = required[Int]("feed_forward_length")
      require(width > 0, s"$family.feed_forward_length is $width, where the dense blocks need a positive width")
      for name <- Seq("expert_shared_count", "expert_shared_feed_forward_length") do
        require(optional[Int](name).forall(_ == 0), s"$family.$name names a shared expert, which this family does not use")

      val scale = routingScale()
      checkAttention()
      checkRouters(dense)
      checkMatrices(dense, width)
      Lfm2MoeConfig(dense, width, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = scale))

    private def routingScale(): Float =
      // The publisher specifies normalized sigmoid routing weights (norm_topk_prob). Its GGUF
      // leaves out the normalization flag, and some files also leave out the unit scale.
      val gating = required[Int]("expert_gating_func")
      require(gating == ExpertGating.Sigmoid.code, s"$family.expert_gating_func is $gating, where the engine runs only sigmoid routing")
      require(optional[Boolean]("expert_weights_norm").forall(identity), s"$family.expert_weights_norm is false, where the engine needs normalized shares")
      val scale = optional[Float]("expert_weights_scale").getOrElse(1f)
      require(scale.isFinite && scale > 0f, s"$family.expert_weights_scale is $scale, where it must be finite and positive")
      scale

    private def checkAttention(): Unit =
      val taps = required[Int]("shortconv.l_cache")
      require(taps > 0, s"$family.shortconv.l_cache is $taps, where the convolution needs a positive tap count")
      val kv = required[IArray[Int]]("attention.head_count_kv")
      require(kv.length == layers && kv.contains(0) && kv.exists(_ > 0),
        s"$family.attention.head_count_kv must name the convolution and attention layers in $layers entries")
      val headDim = optional[Int]("attention.key_length").getOrElse(dim / heads)
      require(headDim > 0 && headDim % 2 == 0, s"$family.attention.key_length is $headDim, where a rotating head needs whole pairs")
      require(optional[Int]("attention.value_length").forall(_ == headDim), s"$family.attention.value_length must match the key length of $headDim")
      require(optional[Int]("rope.dimension_count").forall(_ == headDim), s"$family.rope.dimension_count must match the full head width of $headDim")

    private def checkRouters(dense: Int): Unit =
      for layer <- 0 until layers do
        val router = s"blk.$layer.ffn_gate_inp.weight"
        require(g.tensors.contains(router) == (layer >= dense), s"$router disagrees with $family.leading_dense_block_count of $dense")

      def reject(matches: String => Boolean)(message: String => String): Unit =
        for name <- g.tensors.keysIterator.find(matches) do throw IllegalArgumentException(message(name))

      reject(t => t.endsWith(".bias") && (t.contains(".ffn_") || t.contains(".shortconv.")))(
        name => s"$name is an unsupported projection bias for $family")
      val choices = (dense until layers).iterator.map(choiceName).toSet
      reject(t => t.contains("exp_probs_b") && !choices(t))(
        name => s"$name is a router selection bias that the engine would not use")

    private def checkMatrices(dense: Int, width: Int): Unit =
      for layer <- 0 until layers do
        def matrix(name: String, shape: Int*): Unit =
          val t = g.tensor(s"blk.$layer.$name.weight")
          require(t.shape.sameElements(shape), s"$t must have shape ${shape.mkString("[", "×", "]")}")
        if layer < dense then
          matrix("ffn_gate", width, dim)
          matrix("ffn_up", width, dim)
          matrix("ffn_down", dim, width)
        else
          val fused = s"blk.$layer.ffn_gate_up_exps.weight"
          require(!g.tensors.contains(fused), s"$fused is unsupported for $family, whose experts have separate gate and up matrices")
          matrix("ffn_gate_inp", experts.count, dim)
          matrix("ffn_gate_exps", experts.count, experts.hidden, dim)
          matrix("ffn_up_exps", experts.count, experts.hidden, dim)
          matrix("ffn_down_exps", experts.count, dim, experts.hidden)
          val name = choiceName(layer)
          val choice = g.tensorOpt(name).getOrElse(throw IllegalArgumentException(s"$name is missing from routed layer $layer"))
          require(choice.tpe == GgmlType.F32 && choice.elems == experts.count, s"$choice must have one F32 value for each of ${experts.count} experts")
