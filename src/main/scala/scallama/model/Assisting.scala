package scallama.model

import scallama.Top
import scallama.gguf.GgufFile
import scala.annotation.tailrec

/** A Gemma 4 assistant beside its target: it starts from the target's final states of the
  * pass before and reads the keys and values of the target's sequences.
  *
  * @param lanes the most sequences it drafts for in step (`burst`)
  */
private[scallama] final class Assisting[M <: Transformer & Singleton](val model: M, file: GgufFile, paired: GemmaAssistantConfig, lanes: Int = 1):
  import model.backend

  private val graph      = GemmaAssistant[backend.type](backend, file, model.config, paired, lanes)
  private val dim        = model.config.dim
  private val embeddings = backend.alloc(lanes * dim)
  private val host       = new Array[Float](lanes * dim)

  /** The scaled target embeddings of `tokens`, a row each, on the device. */
  private def inputs(tokens: Seq[Int]): backend.Buf =
    for (token, lane) <- tokens.zipWithIndex do model.embedding(token, host, lane * dim)
    backend.write(embeddings, host, tokens.length * dim)
    embeddings

  private def standing(session: model.Session) = graph.Standing(session.cache, session.position, session.cutAway)

  /** Where a lane of a burst starts: its sequence, the row of the pass before whose final
    * state it starts from, and the token it reads first.
    */
  final case class Start(session: model.Session, row: Int, token: Int)

  /** The assistant bound to one sequence, which it drafts for alone. */
  def bind(session: model.Session): NativeDraft = new NativeDraft:
    def seed(row: Int): Unit = graph.seed(model.finalStates, row)
    def logits(token: Int): Array[Float] = graph.steps(inputs(Seq(token)), Seq(standing(session))).head
    override def top(token: Int, k: Int): Top = graph.stepsTop(inputs(Seq(token)), Seq(standing(session)), k).head

  /** Drafts for several sequences in step, which reads the assistant's weights once a step
    * for all of them. Lane `i` starts as `starts(i)` says, from a state of the pass before
    * (`Transformer.finalStates`, so nothing may have been evaluated since). Every step gives each lane that still
    * proposes what follows its token, the `k` largest logits or without `k` all of them, and
    * `propose` answers with the token the lane goes on with, or with none to end it. The
    * burst ends after `length` steps or when no lane goes on. (A lane that has ended is
    * computed on with the others and not asked again: lanes end early at the end of an
    * answer and where a draft is not confident, and rows are not moved for that.)
    */
  def burst(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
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
