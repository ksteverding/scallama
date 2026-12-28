package scallama

import scallama.model.{Input, Transformer}

/** What a prompt gets of the text that other slots hold. The scheduler calls it on its own thread between passes. */
private trait Prefixes[M <: Transformer & Singleton]:
  val model: M

  /** Gives `target` more of the first inputs of `prompt`. `target` already holds the first `kept`
    * inputs. The extra inputs come from another slot in `slots` if one has more. Returns how many
    * inputs `target` holds then.
    */
  def borrow(target: model.Session, prompt: Array[Input], kept: Int, slots: Iterable[model.Session]): Int

  /** How much of `prompt` another slot in `slots` could give `target` by copying. A model that
    * has no use for a shorter prefix from host memory uses this.
    */
  def offers(target: model.Session, prompt: Array[Input], slots: Iterable[model.Session]): Int = 0

  /** Whether `job` reads on in `slot` in the next pass, with what the other slots give it by now.
    * If not, it waits for one of `earlier` (the requests taken up before it) to read what both
    * have in common.
    */
  def ready(job: Job, slot: model.Session, earlier: Iterator[Job], slots: Iterable[model.Session]): Boolean

  /** `job` is about to read its prompt in `slot`, after the prefix that `slot` already holds. */
  def begins(job: Job, slot: model.Session, slots: Iterable[model.Session]): Unit = ()

  /** `job` is given up in the middle of its prompt. `slot` holds the part of the prompt that was read. */
  def leaves(job: Job, slot: model.Session): Unit = ()

private object Prefixes:
  /** Every slot reads its prompt itself. */
  final class Apart[M <: Transformer & Singleton](val model: M) extends Prefixes[M]:
    def borrow(target: model.Session, prompt: Array[Input], kept: Int, slots: Iterable[model.Session]): Int = kept
    def ready(job: Job, slot: model.Session, earlier: Iterator[Job], slots: Iterable[model.Session]): Boolean = true
