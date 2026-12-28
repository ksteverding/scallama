package scallama.model

import scallama.backend.Span

private[scallama] object Batches:
  /** Rows of the residual stream when a pass can span several batches. */
  inline val ResidualBatches = 4
  def residualRows(batch: Int): Int = Math.multiplyExact(ResidualBatches, batch)

  /** Splits a pass of `n` rows into batches, each given as its first row and its number of rows.
    *
    * Each batch has `maxBatch` rows, or fewer where an image would otherwise cross the end of the
    * batch. The rows of an image attend to each other in both directions and have to go through
    * a layer together.
    *
    * @param spans the segments of rows of the pass; the ones that are not causal are images
    */
  private[model] def apply(n: Int, maxBatch: Int, spans: Seq[Span]): Seq[(Int, Int)] =
    val images = spans.filterNot(_.causal)
    Seq.unfold(0) { first =>
      Option.when(first < n) {
        val end = Math.min(n, first + maxBatch)
        // An image that begins a batch fits in it because no image is larger than a batch.
        val cut = images.find(s => s.row0 > first && s.row0 < end && s.row0 + s.n > end).fold(end)(_.row0)
        ((first, cut - first), cut)
      }
    }
