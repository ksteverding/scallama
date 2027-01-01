package scallama.model

import scallama.Sizes
import scallama.Top
import scallama.gguf.GgufFile
import scala.annotation.tailrec

/** A Gemma 4 assistant that works next to its target. It starts from the target's final states
  * of the pass before, and it reads the keys and values of the target's sequences.
  *
  * @param lanes the most sequences it drafts for at the same time (`draftBatch`)
  */
private[scallama] final class Assisting[M <: Transformer & Singleton](val model: M, file: GgufFile, paired: GemmaAssistantConfig, lanes: Int = 1) extends Proposer[M]:
  import model.backend

  private val graph      = GemmaAssistant[backend.type](backend, file, model.config, paired, lanes)
  private val dim        = model.config.dim
  private val embeddings = backend.alloc(Sizes.elements(lanes, dim))
  private val host       = new Array[Float](Sizes.elements(lanes, dim))

  /** The scaled target embeddings of `tokens`, one row for each token, on the device. */
  private def inputs(tokens: Seq[Int]): backend.Buf =
    for (token, lane) <- tokens.zipWithIndex do model.embedding(token, host, lane * dim)
    backend.write(embeddings, host, tokens.length * dim)
    embeddings

  // It reads keys and values of the target by position, and a Gemma 4 counts the rows of an image like tokens.
  override def takesMedia: Boolean = true

  private def standing(session: model.Session) = graph.Standing(session.cache, session.position, session.cutAway)

  /** The assistant that works for one sequence only and drafts for it alone. */
  def bind(session: model.Session): NativeDraft = new NativeDraft:
    def seed(row: Int): Unit = graph.seed(model.finalStates, row)
    def logits(token: Int): Array[Float] = graph.steps(inputs(Seq(token)), Seq(standing(session))).head
    override def top(token: Int, k: Int): Top = graph.stepsTop(inputs(Seq(token)), Seq(standing(session)), k).head

  /** One step reads the assistant's weights once for all sequences in the batch. Every sequence
    * starts from the final states of the pass before (`Transformer.finalStates`). A sequence that
    * has ended is still computed in the same step as the others, but it is not asked to propose
    * again. A sequence ends early at the end of an answer and where a draft is not confident, and
    * the rows of the batch are not moved when that happens.
    */
  def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
    require(starts.length <= lanes, s"the assistant drafts for at most $lanes sequences in step")
    val at = starts.map(start => standing(start.session))
    @tailrec def go(left: Int, tokens: IndexedSeq[Int], live: Set[Int]): Unit =
      if left > 0 && live.nonEmpty then
        val rows: IndexedSeq[Array[Float] | Top] = k.fold(graph.steps(inputs(tokens), at))(graph.stepsTop(inputs(tokens), at, _))
        val next = tokens.indices.map(lane => Option.when(live(lane))(rows(lane)).flatMap(propose(lane, _)))
        go(left - 1, tokens.indices.map(lane => next(lane).getOrElse(tokens(lane))), live.filter(next(_).isDefined))
    if starts.nonEmpty then
      graph.seed(model.finalStates, starts.map(_.row))
      go(length, starts.map(_.token).toIndexedSeq, starts.indices.toSet)
