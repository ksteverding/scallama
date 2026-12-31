package scallama

import scallama.backend.{Backend, PageAllocation}
import scallama.model.{ModelConfig, SessionCache, Transformer}

/** The memory that the sequences of a loaded model take, and the longest context for which there is enough. */
private object SlotMemory:
  /** Bytes the first sequence's cache begins with. Shared pages reserve every sequence whole (`Engine.cacheBudget`). */
  private def firstCache(model: Transformer, context: Int, pages: Option[PageAllocation]): Long =
    if pages.nonEmpty then 0L else model.cacheBytes(context.min(model.firstPositions))

  /** Loads an image encoder while the first sequence, which comes after it, counts as reserved.
    * The encoder stays on the device only where that sequence and every expert fit next to it.
    */
  def beforeFirst[A](model: Transformer, context: Int, pages: Option[PageAllocation], state: Seq[Long])(encoder: => A): A =
    reserving(model.backend, firstCache(model, context, pages) + model.backend.recurrentBytes(state, 1))(encoder)

  /** Runs `work` while `bytes` that are allocated later count as reserved. */
  def reserving[A](backend: Backend, bytes: Long)(work: => A): A =
    backend.reserve(bytes)
    try work finally backend.reserve(-bytes)

  /** Room for resident experts after trials, decoder weights and media have loaded. `draftBytes`
    * says what a draft in the shared passes takes for each sequence (`Proposer.cacheBytes`).
    */
  def residentContext(model: Transformer, ordinary: Int, slots: Int, pages: Option[PageAllocation], kv: Engine.CacheBudget,
      draft: Option[LoadParts.Draft], state: Seq[Long], resident: Boolean = false, draftBytes: Int => Long = _ => 0L): Int =
    val first = firstCache(model, ordinary, pages)
    val room = model.backend.residentKvRoom(kv.reserved + draft.fold(0L)(_.reserved), first, state)
    // A model whose attention chooses blocks takes by itself a part of the million positions
    // named in its file. Where all its experts fit, it takes as many positions as fit next to
    // them. Its indexer keeps more of every sequence the longer the context: the budget holds
    // every slot's state at `ordinary`, and a shorter context gives some of it back.
    val config = model.config
    val limit = if config.experts.nonEmpty then config.trainedContext.max(ordinary) else ordinary
    def growth(n: Int) = draft.fold(0L)(_.growth(n)) + stateGrowth(model, ordinary, n, slots)
    def cacheBytes(n: Int) = model.cacheBytes(n) + draftBytes(n)
    // Without a device, no room can be won for experts: such a model takes all the context it was trained for.
    val alone = if model.backend.deviceMemory.isEmpty && config.indexer.isEmpty then limit else ordinary
    // With a partial pool, a longer context costs experts nothing until it is used (`ExpertLending`).
    // So every slot may have what all slots can have at once, and none is refused later for
    // memory. The longer passes that fetch experts take their rows first (`experts`).
    // The first estimate counts KV alone. Marks or a separate index can leave less for it.
    val least = if config.nemo.isDefined || config.lightning.isDefined then ordinary.min(SessionCache.First) else ordinary
    lazy val lent = model.backend.lentKvRoom(kv.reserved + draft.fold(0L)(_.reserved), first, state).map(_ - model.longerPassBytes)
      .map(Engine.residentContext(limit, slots, _, cacheBytes, pages, growth, fallback = least).max(least))
    def shared = lent.getOrElse(alone)
    // Experts that all fit free their memory like those of a partial pool where the backend
    // lends, so they shorten no context either. A card of 24 GB took 11,072 positions for
    // qwen3:30b where one of 16 GB took 32,896. Only what needs every expert where it is
    // (`resident`: a prediction block) has the context that leaves them there.
    val whole = room.map(Engine.residentContext(limit, slots, _, cacheBytes, pages, growth, fallback = shared))
    whole.fold(shared)(fitting => if resident then fitting else lent.fold(fitting)(fitting.max))

  /** A change in context or initial slot size changes the cache and the later slots' state together. */
  final case class Reservation(context: Int, first: Int, kv: Engine.CacheBudget):
    def resize(model: Transformer, parallel: Int, free: Option[Long], pages: Option[PageAllocation], draftBytes: Int => Long = _ => 0L)(
        each: Int, newFirst: Int): Reservation =
      if each == context && newFirst == first then this
      else
        val sized = Engine.cacheBudget(each, parallel, free, n => model.cacheBytes(n) + draftBytes(n), pages, grows = model.backend.growsKv, first = newFirst)
        val stateChange = laterState(model, each, parallel, newFirst) - laterState(model, context, parallel, first)
        model.backend.reserve(sized.reserved - kv.reserved + stateChange, sized.lending - kv.lending + stateChange)
        Reservation(each, newFirst, sized)

  /** The first cache size for the initial slot before experts are placed. It is small where
    * experts will borrow unused conversation memory, and `initial` elsewhere.
    */
  def slotFirst(model: Transformer, target: Engine.CacheBudget, draft: Option[LoadParts.Draft], context: Int, sharing: Boolean, initial: Int): Int =
    if sharing || model.placement.isDefined then initial
    else
      val slotState = model.backend.recurrentBytes(model.config.statePlanes(context, context.min(initial)), 1)
      val more = Math.addExact(target.more + slotState, draft.fold(0L)(d => d.growth(context) - d.reserved))
      if model.backend.expertsBorrow || (!model.backend.holdsExperts(more) && model.backend.canLendExperts(more)) then SessionCache.Small else initial

  /** Bytes the state of `slots` sequences takes at a context of `context`, with what Mamba layers keep to undo a pass. */
  def stateBytes(backend: Backend, config: ModelConfig, context: Int, slots: Int): Long =
    backend.recurrentBytes(config.statePlanes(context), slots) + NemoMemory.reserve(backend, config, context, slots)

  /** Bytes the state of `slots` sequences takes beyond what it takes at a context of `ordinary`. */
  def stateGrowth(model: Transformer, ordinary: Int, context: Int, slots: Int): Long =
    def state(n: Int) = stateBytes(model.backend, model.config, n, slots)
    if context == ordinary then 0L else state(context) - state(ordinary)

  /** How many bytes the state of `slots` sequences takes at a context of `context`, beyond what
    * the first slot has of that state from the start.
    */
  def laterState(model: Transformer, context: Int, slots: Int, first: Int): Long =
    stateBytes(model.backend, model.config, context, slots) -
      model.backend.recurrentBytes(model.config.statePlanes(context, context.min(first)), 1)
