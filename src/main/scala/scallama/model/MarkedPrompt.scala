package scallama.model

import scallama.backend.StablePass

/** How the prompt of a question that a model scores is read (`scallama.decision.Ask`): a text, and the question about
  * it, both of tokens. The place between them is marked, and the session goes back there for the next question about
  * the same text.
  *
  * Where a pass can leave a mark inside it, the end of the text and the question are one pass. The question has the
  * numbers it has alone behind the mark: text and question are stretches of their own to the layers, and a row is
  * multiplied alike with however many others (`StablePass.Alike`).
  *
  * What is read of the text before that pass goes by the plan of any prompt. How much that is depends on the length
  * of the question, so a text can be kept in two ways, and scores behind the one and the other differ by rounding.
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
      model.alikePass(session, inputs, marked)(model.backend.stablePass(StablePass.Alike)(model.walk.whole.read(model.walk.x, inputs.length, projected = true, first = marked)))
    }

  /** Reads both. The question goes by `together`, with what whole batches leave of the text before it where a batch has
    * room for both: given the inputs, and how many of them the mark is behind. By `plain` go questions that are longer
    * than a batch or whose rows cannot be multiplied alike.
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

  /** Whether a pass can leave a mark behind a part of its rows, and there is memory for one. What several residual
    * streams or an indexer keep of a sequence is not in the memory of a mark that is made so. A model whose layers
    * remember nothing needs none: its sequences go back to any place.
    */
  private def marksInside(model: Transformer)(session: model.Session): Boolean =
    import model.{backend, config}
    config.streams.isEmpty && config.indexer.isEmpty && (config.memory.isEmpty || backend.keepsAfter && session.recurrentState.roomForMark())
