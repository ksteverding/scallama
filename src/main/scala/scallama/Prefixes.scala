package scallama

import scallama.model.{Input, Transformer}

/** What a prompt gets of the text that other slots hold, asked on the scheduler's thread between passes. */
private trait Prefixes[M <: Transformer & Singleton]:
  val model: M

  /** Gives `target`, which holds the first `kept` inputs of `prompt`, more of them out of another of `slots`,
    * where one has more; how many it holds then.
    */
  def borrow(target: model.Session, prompt: Array[Input], kept: Int, slots: Iterable[model.Session]): Int

  /** How much of `prompt` another of `slots` could give `target` by a copy, for a model that has no use for less from host memory. */
  def offers(target: model.Session, prompt: Array[Input], slots: Iterable[model.Session]): Int = 0

  /** Whether `job` reads on in `slot` with the next pass, with what the other slots give it by now, or waits for
    * one of `earlier`, the requests taken up before it, to read what both have in common.
    */
  def ready(job: Job, slot: model.Session, earlier: Iterator[Job], slots: Iterable[model.Session]): Boolean

  /** `job` is about to read its prompt in `slot`, behind what that holds. */
  def begins(job: Job, slot: model.Session, slots: Iterable[model.Session]): Unit = ()

  /** `job` is given up in the middle of its prompt, of which `slot` holds what was read. */
  def leaves(job: Job, slot: model.Session): Unit = ()

private object Prefixes:
  /** Every slot reads its prompt itself. */
  final class Apart[M <: Transformer & Singleton](val model: M) extends Prefixes[M]:
    def borrow(target: model.Session, prompt: Array[Input], kept: Int, slots: Iterable[model.Session]): Int = kept
    def ready(job: Job, slot: model.Session, earlier: Iterator[Job], slots: Iterable[model.Session]): Boolean = true
