package scallama.cuda

import scallama.model.ModelConfig

private[cuda] object EncoderAttention:
  /** Gemma's global and windowed bidirectional heads must both have a route. */
  def checkWhole(config: ModelConfig, exact: Boolean, blas: Boolean, widths: Set[Int]): Unit =
    if config.wholeText then
      require(config.attention.forall(a => a.kvHeads > 0 && config.heads % a.kvHeads == 0), "EmbeddingGemma needs a whole group of query heads for each of its KV heads")
      val missing = config.attention.iterator.map(_.headDim).filterNot(widths).toSet
      require(exact || blas || missing.isEmpty, s"EmbeddingGemma needs cuBLAS or grouped CUDA attention for head widths ${missing.toSeq.sorted.mkString(", ")}. Use --exact or --backend cpu.")

  enum Route(val name: String, val warps: Option[Int] = None):
    case Portable extends Route("portable")
    case Grouped extends Route("grouped")
    case One extends Route("grouped-1", Some(1))
    case Two extends Route("grouped-2", Some(2))
    case Four extends Route("grouped-4", Some(4))
    case Eight extends Route("grouped-8", Some(8))

  def overrideWay = Overrides.named("encoder_attention", None, Route.values)(_.name)

  def grouped(asked: Option[Route], available: Boolean): Boolean =
    require(available || asked.forall(_ == Route.Portable), "SCALLAMA_ENCODER_ATTENTION grouped mode requires a supported CUDA target and a head width with encoder tiles")
    available && !asked.contains(Route.Portable)

  def block(asked: Option[Route], most: Int, rows: Int, heads: Int, sms: Int): Attention.FusedBlock =
    asked.flatMap(_.warps) match
      case None => Attention.fusedBlock(false, 1, most, rows, heads, sms)
      case Some(n) =>
        require(n <= most, s"grouped-$n exceeds the kernel limit of $most warps")
        Attention.FusedBlock(1, n.min(rows))
