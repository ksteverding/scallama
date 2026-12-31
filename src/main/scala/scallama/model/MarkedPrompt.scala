package scallama.model

import scallama.backend.StablePass

/** How the prompt of a question that a model scores is read (`scallama.decision.Ask`): a text
  * and the question about it, both as tokens. The point between them is marked. For the next
  * question about the same text, the session goes back to that mark.
  *
  * Where a pass can leave a mark inside itself, the end of the text and the question are one
  * pass. The question gets the same numbers as when it is read alone behind the mark. The
  * layers see text and question as separate segments, and a row is multiplied the same way
  * with however many other rows (`StablePass.Alike`).
  *
  * What is read of the text before that pass follows the plan of any prompt. How much that is
  * depends on the length of the question. So a text can be kept in two ways, and the scores
  * that follow the two ways differ by rounding.
  */
private[model] object MarkedPrompt:
  /** The logits that follow `question`. */
  def logits(model: Transformer)(session: model.Session, text: Array[Input], question: Array[Input]): Array[Float] =
    marking(model)(session, text, question)(session.eval(_)) { (inputs, marked) =>
      model.alikePass(session, inputs, marked)(model.logitsOf(session, inputs.length - 1))
    }

  /** The projected state of the model at each input of `question`. */
  def states(model: Transformer)(session: model.Session, text: Array[Input], question: Array[Input]): Array[Float] =
    marking(model)(session, text, question)(session.states(_, projected = true)) { (inputs, marked) =>
      model.alikePass(session, inputs, marked)(model.backend.stablePass(StablePass.Alike)(model.layerPass.whole.read(model.layerPass.x, inputs.length, projected = true, first = marked)))
    }

  /** Does the reading for both `logits` and `states`. The question goes by `together`, with what
    * whole batches leave of the text before it, where a batch has room for both. `together` is
    * given the inputs and how many of them come before the mark. A question that is longer than
    * a batch, or whose rows cannot be multiplied alike, goes by `plain`.
    */
  private def marking[A](model: Transformer)(session: model.Session, text: Array[Input], question: Array[Input])(plain: Array[Input] => A)(together: (Array[Input], Int) => A): A =
    import model.{config, maxBatch, placement}
    require(question.nonEmpty, "a prompt has inputs behind its mark")
    session.overflow(text.length + question.length).foreach(throw _)
    val alike  = config.causal && placement.isEmpty && model.multipliesAlike && question.length <= maxBatch
    val left   = text.length % maxBatch
    val beside = if alike && left + question.length <= maxBatch && marksInside(model)(session) then left else 0
    val (before, last) = text.splitAt(text.length - beside)
    if before.nonEmpty then session.eval(before): Unit
    if last.isEmpty then session.mark()
    if alike then together(last ++ question, last.length) else plain(question)

  /** Whether a pass can leave a mark behind some of its rows, and whether there is memory for
    * one. A model with several residual streams or an indexer keeps per-sequence state that
    * such a mark does not save. A model whose layers remember nothing needs no mark: its
    * sequences can go back to any point.
    */
  private def marksInside(model: Transformer)(session: model.Session): Boolean =
    import model.{backend, config}
    config.streams.isEmpty && config.indexer.isEmpty && (config.memory.isEmpty || backend.keepsAfter && session.recurrentState.roomForMark())
