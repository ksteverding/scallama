package scallama.model

import scallama.Top
import scallama.backend.{Backend, KvLayout, KvLost, MemoryFault}
import scallama.gguf.GgufFile
import scala.annotation.tailrec
import scala.util.control.NonFatal

/** Drafts for a single active Inkling 2 sequence with its packaged DSpark drafter (`DSparkBlock`).
  *
  * During single-sequence target passes it captures the states entering the configured visits and
  * after the target's output normalization. Multi-sequence passes skip the reader altogether so
  * concurrent requests pay no drafting overhead. `follow` collects retained rows for the draft
  * cache, and `draftBatch` proposes up to `proposals` tokens in one block followed by the
  * recurrent Markov head.
  *
  * The single draft cache begins at `initialPositions` so the global middle layer does not reserve
  * gigabytes for a short conversation, and grows on demand up to `positions`. Conversations and
  * experts come first for device memory: on a shortage this drafter releases its weights, cache
  * and checkpoint states and the target continues without drafting.
  */
private[scallama] final class DSparkDrafter[M <: Transformer & Singleton](
    val model: M, draft: GgufFile, config: DSparkConfig, proposals: Int, positions: Int,
    initialPositions: Int = SessionCache.First,
) extends Proposer[M], LayerReader:
  import model.backend

  private val limit = positions.min(config.context)
  private val start = DSparkDrafter.initialPositions(config, limit, initialPositions)

  private final case class History(
      session: Option[Transformer#Session] = None,
      from: Int = 0,
      rows: Int = 0,
      written: Int = 0,
  ):
    def of(other: Transformer#Session): Boolean = session.exists(_ eq other)
    def end: Int = from + rows
    /** The prefix up to `at` if the windowed rings still hold the window before it. */
    def upTo(at: Int, layout: KvLayout): Option[History] =
      Option.when(at >= from && at <= end && layout.rewindFloor(written) <= at - from)(copy(rows = at - from))
    def wrote(until: Int): History = copy(written = written.max(until))

  private val emptyHistory: History = History()
  // The last `buffered` rows of history are still in the tap buffers. They have no KV yet.
  private final case class State(kv: backend.KvCache, layout: KvLayout, history: History, buffered: Int = 0)

  private final class Loaded:
    val block = DSparkBlock[model.type](model, draft, config, proposals, model.maxPass, limit)
    val fRnn  = backend.alloc(config.dim)

  private val loaded = Dispensable(backend, "the Inkling 2 DSpark draft")(Loaded())
  // Owned by the decoder worker; kept outside `Dispensable` so `grownKv` can replace and free it.
  private var state: Option[State] =
    try
      val firstLayout = DSparkBlock.layout(config, start)
      val kv = backend.kvCache(firstLayout)
      model.layerPass.checks.prepare(): Unit
      model.layerPass.showLayers(Some(this))
      Some(State(kv, firstLayout, emptyHistory))
    catch case NonFatal(error) =>
      loaded.giveBack(_ => ()): Unit
      model.layerPass.checks.giveBack(): Unit
      throw error

  private def historyFor(s: State, session: Transformer#Session, at: Int): History =
    val h = s.history
    Option.when(h.of(session) && session.history.stayed >= at)(h)
      .flatMap(_.upTo(at, s.layout))
      .getOrElse(History(Some(session), from = at))

  /** Grows the single draft cache when a long conversation outgrows its initial allocation. */
  private def ensureRoom(needed: Int, kept: Int): Boolean = state match
    case None => false
    case Some(s) if needed <= s.layout.positions => true
    case Some(_) if needed > limit || !backend.growsKv => false
    case Some(s) =>
      val bigger = DSparkDrafter.grownSize(s.layout.positions, needed, limit)
      val wanted = Seq(bigger, needed).distinct.map(DSparkBlock.layout(config, _))
      try
        val grown = backend.grownKv(s.kv, wanted, kept)
        grown.layout match
          case Some(nextLayout) =>
            state = Some(s.copy(kv = grown.cache, layout = nextLayout))
            true
          case None =>
            state = Some(s.copy(kv = grown.cache))
            giveBack(): Unit
            false
      catch
        case _: KvLost =>
          state = None
          giveBack(): Unit
          false
        case error if MemoryFault.allocationFailed(error) =>
          giveBack(): Unit
          false

  override def alone: Boolean = true
  override def singleSequenceOnly: Boolean = true
  override def takesMedia: Boolean = true
  override def whole: Boolean = true
  override def most: Int = if loaded.held.isEmpty || state.isEmpty then 0 else proposals

  override def giveBack(): Boolean =
    val released = loaded.giveBack { _ =>
      model.layerPass.showLayers(None)
      state.foreach(s => backend.releaseKv(s.kv))
      state = None
    }
    model.layerPass.checks.giveBack() || released

  override def rehearse(context: Int): Unit =
    try super.rehearse(context)
    finally state = state.map(_.copy(history = emptyHistory, buffered = 0))

  /** A stretch of plain steps needs just one batch of context projections. Flush it before
    * using the taps for a longer pass, changing history or asking for a proposal.
    */
  private def flush(on: Loaded, s: State): Unit =
    if s.buffered > 0 then
      on.block.append(on.block.Cache(s.kv, on.fRnn, s.layout), s.history.rows - s.buffered, 0, s.buffered)
      state = Some(s.copy(buffered = 0))

  override def before(layer: Int, rows: Int): Unit =
    try
      if loaded.held.exists(_.block.passRows < rows) then giveBack(): Unit
      else loaded.use { on =>
        if layer == 0 && rows > 1 then state.foreach(flush(on, _))
        on.block.takeBefore(layer, rows, state.fold(0)(_.buffered))
      }
    catch case error if MemoryFault.allocationFailed(error) && giveBack() => ()

  override def after(layer: Int, rows: Int): Unit =
    try loaded.use(on => on.block.takeAfter(layer, rows, state.fold(0)(_.buffered)))
    catch case error if MemoryFault.allocationFailed(error) && giveBack() => ()

  override def follows(session: model.Session): Boolean =
    loaded.held.isDefined && state.exists { s =>
      val h = s.history
      h.of(session) && h.rows > 0 && h.end == session.position &&
        session.history.stayed == h.end && h.rows + config.blockSize <= limit
    }

  override def follow(session: model.Session, kept: Int, next: Option[Int], first: Int): Unit =
    if kept > 0 then state.foreach { s =>
      val at      = session.position - kept
      val before  = historyFor(s, session, at)
      val endRows = before.rows + kept
      if endRows > limit then state = Some(s.copy(history = emptyHistory, buffered = 0))
      else if ensureRoom(endRows, before.rows) then loaded.use { on =>
        state.foreach { cur =>
          val history = before.copy(rows = endRows, written = before.written.max(endRows))
          if kept == 1 && first == 0 && before == cur.history then
            val queued = cur.copy(history = history, buffered = cur.buffered + 1)
            state = Some(queued)
            if queued.buffered == on.block.passRows then flush(on, queued)
          else
            flush(on, cur)
            on.block.append(on.block.Cache(cur.kv, on.fRnn, cur.layout), before.rows, cur.buffered + first, kept)
            state = Some(cur.copy(history = history, buffered = 0))
          session.history.noted()
        }
      }
    }

  override def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
    if starts.nonEmpty then
      require(starts.sizeIs == 1 && follows(starts.head.session), "the DSpark draft starts behind the rows it has read for one sequence")
      val start = starts.head
      val count = length.min(proposals)
      val (kept, need) = state.fold((0, 0))(s => (s.history.rows, s.history.rows + count + 1))
      if ensureRoom(need, kept) then loaded.use { on =>
        state.foreach { cur =>
          flush(on, cur)
          val h = cur.history
          on.block.propose(on.block.Cache(cur.kv, on.fRnn, cur.layout), h.rows, start.token, count, k)(propose(0, _))
          state = Some(cur.copy(history = h.wrote(h.rows + count + 1), buffered = 0))
        }
      }

private[scallama] object DSparkDrafter:
  /** Initial cache capacity: small enough to avoid reserving gigabytes for a global middle layer,
    * large enough to hold a block and a typical prompt without immediate growth.
    */
  def initialPositions(config: DSparkConfig, positions: Int, first: Int = SessionCache.First): Int =
    positions.min(config.context).min(first.max(config.blockSize))

  @tailrec private def grownSize(current: Int, needed: Int, limit: Int): Int =
    if current >= needed || current >= limit then current.min(limit)
    else grownSize((current.toLong * 2L).min(limit.toLong).toInt, needed, limit)

  /** Device bytes needed at start by the drafter, its initial cache and the two verification checkpoints. */
  def bytes(backend: Backend, file: GgufFile, target: ModelConfig, config: DSparkConfig, positions: Int, passRows: Int): Long =
    val checks = backend.recurrentBytes(target.statePlanes(positions), CheckStates.Places)
    DSparkBlock.bytes(backend, file, config, initialPositions(config, positions), passRows) + checks
