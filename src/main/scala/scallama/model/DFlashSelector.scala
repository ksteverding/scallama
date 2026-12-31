package scallama.model

import scallama.{dot, loop, Top}
import scallama.gguf.Dequant
import scala.annotation.tailrec

/** Reranks the draft's candidates from left to right. The token chosen for one mask
  * becomes the predecessor for the next, starting with the pending target token.
  */
private[model] final class DFlashSelector[W](weights: DFlashWeights.Selector[W], c: DFlashConfig):
  import c.{rank, topK, vocab}

  // The decoder worker overwrites these arrays for each row. Top.ordered copies the scores.
  private val context   = new Array[Float](rank)
  private val successor = new Array[Float](rank)
  private val scores    = new Array[Float](topK)

  /** Only this sequence's candidates are passed in. Its projected rows start at row
    * `first` of the batch in `hidden`. A missing or unusable row ends the draft.
    */
  def select(pending: Int, candidates: IndexedSeq[Top], hidden: Array[Float], first: Int)(propose: Top => Option[Int]): Unit =
    val count = candidates.length.min(hidden.length / rank - first)
    @tailrec def next(row: Int, previous: Int): Unit =
      if row < count && valid(previous) then
        rerank(previous, candidates(row), hidden, (first + row) * rank).flatMap(propose) match
          case Some(token) => next(row + 1, token)
          case None => ()
    if first >= 0 then next(0, pending)

  private def valid(token: Int): Boolean = token >= 0 && token < vocab

  private def rerank(previous: Int, raw: Top, hidden: Array[Float], offset: Int): Option[Top] =
    if !raw.complete || raw.indices.length != topK || raw.values.length != topK || !raw.indices.forall(valid) then None
    else
      Dequant.row(weights.predecessor, previous, context)
      loop(rank)(j => context(j) *= hidden(offset + j))
      loop(topK) { i =>
        Dequant.row(weights.successor, raw.indices(i), successor)
        scores(i) = (raw.values(i) + dot(context, 0, successor, 0, rank)).toFloat
      }
      Option.when(scores.forall(_.isFinite))(Top.ordered(raw.indices, scores, topK))
