package scallama.model

import scallama.Top
import scallama.backend.MemoryFault
import scallama.gguf.GgufFile

/** Drafts for the sequences of a Muse Glimmer with its DFlash2 file (`DFlashBlock`). The draft reads
  * hidden states of the target. It takes them during every pass, `follow` adds the rows that stay to
  * the sequence's own cache, and the next draft starts behind the last of them.
  *
  * A sequence's rows are numbered from the first one the draft read. It never needs more than its
  * window, so of a longer pass it reads the last rows alone. It begins anew where a sequence continues
  * with rows that no pass read. Until the window is full again its proposals are right a little less
  * often.
  *
  * The sequences and their passes come first for the memory of the device. Where they find none and
  * nothing else can give any, the draft gives back all it has there (`giveBack`).
  *
  * @param slots the most sequences that are followed at a time
  */
private[scallama] final class DFlashDrafter[M <: Transformer & Singleton](
    val model: M, draft: GgufFile, config: DFlashConfig, slots: Int, proposals: Int,
) extends Proposer[M], LayerReader:
  import model.backend

  /** What the draft has on the device. */
  private final class Loaded:
    val block = DFlashBlock[M](model, draft, config, slots, proposals, model.maxPass)

    private val caches = Vector.fill(slots)(block.newCache())

    /** The rows of one sequence that are in the cache of `slot`.
      *
      * @param from    the position in the sequence of the first of them
      * @param written rows the ring was written to, proposals included: they tell what a step back can still find
      */
    final case class History(slot: Int, session: Option[Transformer#Session] = None, from: Int = 0, rows: Int = 0, written: Int = 0):
      def cache: block.Cache = caches(slot)
      def of(other: Transformer#Session): Boolean = session.exists(_ eq other)
      def end: Int = from + rows
      /** The rows before position `at`, if the ring still has the window before it. */
      def upTo(at: Int): Option[History] =
        Option.when(at >= from && at <= end && block.layout.rewindFloor(written) <= at - from)(copy(rows = at - from))
      def wrote(until: Int): History = copy(written = written.max(until))

    // The sequence that was followed last comes first, and a new one takes the place of the last.
    var histories = Vector.tabulate(slots)(History(_))

    def of(session: Transformer#Session): Option[History] = histories.find(_.of(session))

    /** The history that `session` continues at position `at`. */
    def history(session: Transformer#Session, at: Int): History =
      val own = of(session)
      own.filter(_ => session.history.stayed >= at).flatMap(_.upTo(at)).getOrElse(History(own.getOrElse(histories.last).slot, Some(session), at))

    def keep(now: History): Unit = histories = now +: histories.filterNot(_.slot == now.slot)

  private val loaded = Dispensable(backend, "the DFlash2 draft")(Loaded())
  model.layerPass.showLayers(Some(this))

  override def giveBack(): Boolean = loaded.giveBack(_ => model.layerPass.showLayers(None))

  override def most: Int = if loaded.held.isEmpty then 0 else proposals

  // It reads the target's hidden states, and a row of an image has them as a token has.
  override def takesMedia: Boolean = true

  // The block has as many rows whatever is asked of it. Only the scores are made for the rows asked for.
  override def whole: Boolean = true

  /** The draft only reads what the target's pass has computed. Where it finds no memory to do so, it goes
    * and the pass goes on.
    */
  def after(layer: Int, rows: Int): Unit =
    try loaded.use(_.block.take(layer, rows))
    catch case error if MemoryFault.allocationFailed(error) && giveBack() => ()

  override def follows(session: model.Session): Boolean =
    loaded.held.flatMap(_.of(session)).exists { h =>
      h.rows > 0 && h.end == session.position && session.history.stayed == h.end && h.rows + config.blockSize <= config.context
    }

  override def follow(session: model.Session, kept: Int, next: Option[Int], first: Int): Unit = loaded.use { on =>
    val rows = kept.min(config.window - 1)
    if rows > 0 then
      val before = on.history(session, session.position - rows)
      if before.rows + rows <= config.context then
        on.block.append(before.cache, before.rows, first + kept - rows, rows)
        on.keep(before.copy(rows = before.rows + rows).wrote(before.rows + rows))
        session.history.noted()
  }

  def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit = loaded.use { on =>
    if starts.nonEmpty then
      val histories = starts.map { start =>
        require(follows(start.session), "the draft starts behind the rows it has read")
        on.of(start.session).get
      }
      val lanes = starts.lazyZip(histories).map((start, h) => on.block.Lane(h.cache, h.rows, start.token))
      on.block.propose(lanes.toIndexedSeq, length)(propose(_, _))
      histories.foreach(h => on.keep(h.wrote(h.rows + config.blockSize)))
  }
