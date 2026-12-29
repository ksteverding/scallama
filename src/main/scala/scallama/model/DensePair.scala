package scallama.model

import scallama.Comparison.middleFour

/** Measures the two ways the ordinary scheduler can serve two independent decode rows.
  *
  * It can take them together in one batch, or give each row its single-row prefetch plan.
  * Both timed paths end at the greedy logits.
  */
private[scallama] object DensePair:
  final case class Times(batch: Long, singles: Long):
    def separate: Boolean = batch > singles
    def describe(layout: String, route: String): String =
      val chosen = if separate then "serving singletons" else "serving together"
      f"Dense two-request check: $layout $route batch (2 rows) ${batch / 1e6}%.1f ms, two singletons ${singles / 1e6}%.1f ms, $chosen."

  def measure(model: Transformer, positions: Int, paged: Boolean, clock: () => Long = System.nanoTime): Times =
    def slot() = model.newSession(positions.min(DensePlacement.ProbePasses), paged, model.firstPositions, cuts = false, pages = false)
    val left = slot()
    try
      val right = slot()
      try
        val parts = Seq(left, right).map(_ -> Array(Input.token(0)))
        // Keep both first KV pages live across samples as they are during generation.
        model.evalTogetherTop(parts, Sources.none, 1)
        def pass(together: Boolean): Long =
          parts.foreach((s, _) => s.truncate(1))
          val start = clock()
          if together then model.evalTogetherTop(parts, Sources.none, 1)
          else parts.foreach(p => model.evalTogetherTop(Seq(p), Sources.none, 1))
          (clock() - start).max(1L)
        // Discard the warmup pair, then alternate order and take each median.
        val rounds = Vector.tabulate(DensePlacement.ProbePasses / 2) { i =>
          if i % 2 == 0 then Times(pass(true), pass(false)) else
            val singles = pass(false)
            Times(pass(true), singles)
        }.tail
        Times(middleFour(rounds.map(_.batch)), middleFour(rounds.map(_.singles)))
      finally right.release()
    finally left.release()
