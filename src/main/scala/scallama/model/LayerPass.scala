package scallama.model

import scallama.Sizes
import scallama.{EmbeddingCancellation, withValue}
import scallama.backend.{AxisPositions, Backend, CpuBackend, CpuKvRows, Heads, ForeignRows, KeptAfter, KvCacheType, KvLayout, KvPages, MemoryFault, Span, StablePass}
import scallama.gguf.GgufFile
import scala.collection.mutable
import scala.util.control.NonFatal

/** Takes the rows of a pass as some of its layers leave them, for a draft that starts from the
  * target's hidden states. It is called inside the pass. A backend can launch a pass ahead and
  * repeat it (`Backend.launchEarly`), so a reader writes only buffers of its own, and all of them
  * again in the next pass.
  */
private[scallama] trait LayerReader:
  /** Whether this reader follows passes of one sequence alone. Multi-sequence passes skip it. */
  def singleSequenceOnly: Boolean = false
  /** Layer `layer` is about to read the `rows` rows of the pass from `LayerPass.x`. */
  def before(layer: Int, rows: Int): Unit = ()
  /** Layer `layer` has left the `rows` rows of the pass in `LayerPass.x`. */
  def after(layer: Int, rows: Int): Unit
  /** Gives up its memory and with it the reading, and says whether it could. */
  def giveBack(): Boolean

private[scallama] object LayerReader:
  // The scheduler can send just one sequence to a pass while others wait for its prefix.
  private val paused = ScopedValue.newInstance[Boolean]()
  def withoutSolo[A](work: => A): A = paused.withValue(true)(work)
  def solo: Boolean = !paused.isBound

  /** `work` of `reader` inside a pass. A reader only looks at what the pass computes: where it finds no
    * memory to do so, it goes and the pass goes on.
    */
  private[model] def reading(reader: LayerReader)(work: LayerReader => Unit): Unit =
    try work(reader)
    catch case error if MemoryFault.allocationFailed(error) && reader.giveBack() => ()

/** Global layer numbers and sequence positions have the same meaning on both devices. The keys
  * and values of a staged layer leave the card for the processor's cache. A run of several rows
  * attends on the card to a copy of that cache's rows. A single row attends on the processor.
  * The thread running the model runs one pass at a time. The layers reuse the residual
  * stream and the host buffers in that order.
  */
private[model] final class LayerPass[B <: Backend & Singleton](val stack: Layers[B], config: ModelConfig, file: GgufFile,
    maxBatch: Int, atFirst: Int, placement: Option[DensePlacement], positions: Int = 0, longest: Int = 0):
  val backend: stack.backend.type = stack.backend
  import backend.Buf
  import config.dim

  final case class Run(cache: backend.KvCache, memory: Option[backend.Memory], span: Span, places: Option[AxisPositions],
      pages: Option[PoolPages[backend.KvCache, Buf]], host: Option[DenseState], tails: Option[ConvTails] = None, index: Option[backend.Memory] = None,
      firsts: Option[Array[Int]] = None, after: Vector[KeptAfter[backend.Memory]] = Vector.empty):
    def card =
      val live = if after.isEmpty then memory else memory.map(backend.keepingAfter(_, after))
      stack.Run(cache, live, span, places, pages, tails, index, firsts)
    def within(first: Int, count: Int): Option[Run] =
      val from = Math.max(span.row0, first)
      val until = Math.min(span.row0 + span.n, first + count)
      require(span.causal || from >= until || (from == span.row0 && until == span.row0 + span.n), "an image may not be split between batches")
      Option.when(from < until) {
        val skipped = from - span.row0
        copy(span = span.copy(row0 = from - first, n = until - from, pos0 = span.pos0 + skipped),
          // A boundary belongs to the batch that processes its last token.
          after = after.collect { case k if k.rows > skipped && k.rows <= until - span.row0 => k.copy(rows = k.rows - skipped) },
          places = places.map(p => p.copy(at = p.at.slice(3 * skipped, 3 * (until - span.row0)))),
          firsts = firsts.map { of => // the blocks that this part completes
            val block = config.indexer.get.block
            def completed(rows: Int) = 3 * ((span.pos0 + rows) / block - span.pos0 / block)
            of.slice(completed(skipped), completed(until - span.row0))
          })
      }

  private val stage = placement.flatMap(_.stage)
  // Keep the budgeted host array when the number of rows becomes smaller. Replacing it during
  // admission would briefly charge both arrays against a heap that may already be full.
  private final class Residual(val rows: Int, val maxPass: Int, kept: Option[Array[Float]] = None):
    private val values = stack.sized(rows, dim, "the residual stream")
    val host: Array[Float] = kept.getOrElse(new Array[Float](values))
    val buffer: Buf = backend.alloc(values)
    // A buffer for one batch of a pass that has several batches.
    val part: Buf = backend.alloc(if maxPass > maxBatch then stack.sized(maxBatch, dim, "a residual batch") else 1)

  // Only the worker loading the model replaces these buffers. Every request reuses the final pair.
  private var residual = Residual(if atFirst == maxBatch then atFirst else placement.fold(atFirst)(_.residualRows.max(atFirst)), atFirst)
  def residualRows: Int = residual.rows

  // Set at load and cleared when the draft gives its memory back, both by the thread that runs the passes.
  private var reader = Option.empty[LayerReader]

  /** Shows the layers of every pass to `to`. The layers that a split model has on the processor are not shown. */
  def showLayers(to: Option[LayerReader]): Unit =
    require(to.isEmpty || placement.isEmpty, "a draft can read the layers of a model that is whole on one device")
    reader = to

  /** The most rows of a pass, which goes through each layer one batch after another. */
  def maxPass: Int = residual.maxPass
  def x: Buf = residual.buffer
  private def part: Buf = residual.part
  def embedHost: Array[Float] = residual.host

  /** Before the first request, the residual stream holds no live data. Its device pages go back
    * before the replacement is allocated, so the two never need memory at the same time. If the
    * allocation fails, the load is unwound.
    */
  private def discardResidual(): Unit = Seq(residual.buffer, residual.part).foreach(backend.discardResidual)

  def trimResidual(): Boolean =
    if residualRows <= maxPass then false else
      discardResidual()
      residual = Residual(maxPass, maxPass, Some(embedHost))
      true

  /** Sets up the longer passes of `longest` rows for a model whose experts do not all fit. This
    * runs at load, before the pool of experts is sized.
    */
  def lengthenPasses(): Unit = if longest > maxPass then
    discardResidual()
    stack.lengthen(longest)
    residual = Residual(longest, longest)

  /** Bytes of the device that `lengthenPasses` would take, as they are allocated. */
  def longerPassBytes: Long = if longest <= maxPass then 0L else
    (Seq((longest - maxPass).toLong * dim, maxBatch.toLong * dim) ++ stack.longer(longest)).map(values => backend.allocationBytes(values * 4)).sum

  /** Joins complete streamed passes. A tail that the processor handles entirely keeps its own pass
    * and arithmetic. A single row that would prefetch weights belongs in the streamed pass.
    */
  def promptRows(rows: Int): Int =
    if rows <= maxPass || residualRows == maxPass then maxPass else
      stage.filter(_.prefers(maxPass)).fold(maxPass) { s =>
        if rows > residualRows then residualRows / maxPass * maxPass else
          val tail = rows % maxPass
          val hostOnly = tail > 0 && !s.prefers(tail) && (tail > 1 || s.overlap.isEmpty)
          if hostOnly then rows - tail else rows
      }

  private val timing = placement.flatMap(_.timing)
  private val first = placement.fold(0)(_.count)
  val hostStates = for p <- placement; size <- config.memory yield
    require(p.stage.isEmpty, "layers with recurrent state must stay on the device that holds their state")
    HostStates[backend.Memory](p.processor, config.recurrent.take(first).count(identity), size)
  private val prefix = placement.map(p => HostLayers(p))

  def sessionCapacity(requested: Int): Int =
    val limit = placement match
      case Some(p) if p.residentPair => p.context
      case _ => config.trainedContext
    LongRope.sessionCapacity(config.longRope, positions, requested.min(limit))

  def initialPositions(requested: Int): Int = placement match
    case Some(p) if p.residentPair => p.context
    case _ => requested

  /** One cache decides which rows to remove. Only a resident pair has two private
    * caches that can make exactly the same move. If either move or rotation fails,
    * the caches may disagree and the scheduler must discard the session.
    */
  def rotation(session: Transformer#Session, requested: Boolean): Option[TurnFirst[backend.KvCache]] =
    if !requested || !backend.cutsKv || !config.cutsRows then None
    else placement match
      case None => Some(stack.rotateFirst)
      case Some(p) if p.residentPair && p.processor.cutsKv =>
        Some(new TurnFirst[backend.KvCache]:
          override def supportsPool: Boolean = false
          @scala.annotation.nowarn("msg=Catching Throwable") // Moving or rotating keys can run out of heap after one range changed.
          private def together(work: => Unit): Unit =
            try work
            catch case error: Throwable =>
              session.damaged.set(true)
              throw error

          override def cut(device: Backend)(cache: device.KvCache, rows: Int, drop: Int, used: Int): Unit = together:
            device.cutKv(cache, rows, drop, used)
            p.processor.cutKv(session.host.get.cache, rows, drop, used)

          def apply(cache: backend.KvCache, layout: KvLayout, rows: Int, by: Int, used: Int): Unit = together:
            stack.rotateFirst(cache, layout, rows, by, used)
            prefix.get.turnFirst(session.host.get.cache, rows, by, used))
      case _ => None

  /** A CPU allocation can fail or the caller can interrupt a pass after it
    * reserved pages. Release both reservations before propagating the error.
    */
  def repairable(error: Throwable): Boolean = error match
    case _: OutOfMemoryError | _: InterruptedException => placement.exists(_.residentPair)
    case _ => NonFatal(error)

  /** A verification can fail while copying the combined result, after the
    * last pass committed. A cut pair starts over. An earlier chunk may
    * already have reset it to a usable empty session.
    */
  def failedVerification(session: Transformer#Session, start: Int, chunked: Boolean): Unit =
    val pair = placement.exists(_.residentPair)
    if pair && session.cutAway > 0 then session.failedPass()
    else if session.position > start then session.truncate(start): Unit
    if chunked && session.position != start && !(pair && session.position == 0) then session.damaged.set(true)

  /** Refuses what a pass cannot do together, before it changes any of the sequences.
    * @param contexts of the sequences
    * @param checking whether it checks proposals
    */
  def admit(contexts: Seq[Int], checking: Boolean): Unit =
    // NemoChonk's layers read each sequence by itself.
    require(config.nemo.isDefined || contexts.map(config.choosesBlocks).distinct.sizeIs == 1,
      "sequences of one pass all read chosen blocks or none does: give them contexts on one side of what attention reads whole")
    require(!checking || config.memory.isEmpty || contexts.sizeIs == 1 && backend.keepsAfter,
      "a model that remembers checks the proposals of one sequence at a time, on a backend that keeps its states between them")

  def checkBatch(parts: Seq[(Transformer#Session, Array[Input])], outputs: LogitRows, scheduled: Boolean): Unit =
    if placement.exists(_.residentPair) && !scheduled && parts.size > 1 then LayerSplit.checkBatch(parts)
    else for i <- parts.indices if !outputs.reserved(i, scheduled) do parts(i)(0).overflow(parts(i)(1).length).foreach(throw _)

  def placed[A](split: DensePlacement, parts: Seq[Transformer#Part], decode: Boolean)(run: => A): A =
    // A direct request may already have removed rows. Check cancellation
    // inside the pass's repair handler so it can restart both ranges.
    if split.residentPair then EmbeddingCancellation.check()
    // A direct batch can cut now that every sequence has its pages.
    if split.residentPair && parts.size > 1 then
      for part <- parts if !part.reserved && part.session.slides do
        part.session.overflow(part.inputs.length).foreach(throw _)
    val single = parts.size == 1 && parts.head.inputs.length == 1
    def compute() = backend.expertPass(parts.forall(_.inputs.length == 1)) {
      if decode || single then backend.stableDecode(run) else backend.stablePass(StablePass.Prefill)(run)
    }
    def timed() = if single then split.singleRow(compute()) else compute()
    split.timing.fold(timed())(_.pass(parts.map(_.inputs.length).sum, parts.head.session.position)(timed()))

  val checks = CheckStates[backend.type](backend, config)(hostStates)

  val whole = WholeText[B, stack.type](stack, config, maxBatch)

  def textStates(x: Buf, inputs: Array[Input], projected: Boolean, cache: backend.KvCache, host: Option[DenseState]): Array[Float] =
    whole.states(x, inputs, projected) { rows =>
      for processor <- prefix; state <- host do processor.text(rows, state.cache)
      whole.advance(x, rows, first until config.layers, cache, identity, l => placement.flatMap(_.stage).foreach(_.select(l)))
    }

  private final class HostLayers(p: DensePlacement):
    private val cpu = p.processor
    private val weights = Weights[cpu.type](cpu, file, config, end = Some(p.count), positions = positions, finalNorm = !p.residentPair)
    private val layers = Layers[cpu.type](weights, config, maxBatch)
    private val slice = new Array[Float](if atFirst > maxBatch then maxBatch * dim else 0)
    private def placed(runs: Seq[Run]) = runs.map { r =>
      val memory = hostStates.map(_.run(r.memory.get, r.after))
      layers.Run(r.host.get.cache, memory, r.span, r.places)
    }
    def turnFirst(cache: CpuBackend.Kv, rows: Int, by: Int, used: Int): Unit =
      layers.rotateFirst(cache, cache.layout, rows, by, used)

    private val packed = cpu.kvFormat == KvCacheType.Q8

    private lazy val whole = WholeText[cpu.type, layers.type](layers, config, maxBatch)
    private lazy val textInput = cpu.alloc(Sizes.elements(maxBatch, dim))
    def text(rows: IndexedSeq[TextRows], cache: CpuBackend.Kv): Unit =
      whole.advance(textInput, rows, 0 until p.count, cache, identity)

    def run(l: Int, embedded: Array[Float], n: Int, start: Int, count: Int, runs: Seq[Run], fixed: Boolean): Unit =
      val x = if n == count then embedded else slice
      if n != count then System.arraycopy(embedded, start * dim, x, 0, count * dim)
      layers(l, x, count, placed(runs), fixed)
      if n != count then System.arraycopy(x, 0, embedded, start * dim, count * dim)

    // Read only the used rows. Reuse these arrays across the layers of this shape in the pass.
    private final class Bridge(n: Int, qWidth: Int, kvWidth: Int):
      private lazy val queries = new Array[Float](Sizes.elements(n, qWidth))
      private val keys = new Array[Float](Sizes.elements(n, kvWidth))
      private val values = new Array[Float](Sizes.elements(n, kvWidth))
      private lazy val result = new Array[Float](Sizes.elements(n, qWidth))

      /** The attention of layer `l` for the runs of a batch. The keys and values of all runs come
        * down to the processor, for the cache that later tokens are decoded from. The runs of
        * `there` attend on the card, which is handed a copy of that cache's rows. The other runs
        * also send their queries, attend on the processor, and get the result back, before the
        * card writes the rows of its runs.
        */
      def attend(l: Int, runs: Seq[Run], fixed: Boolean, there: Run => Boolean, walk: AnyRef)(q: Buf, k: Buf, v: Buf, out: Buf): Unit =
        val (card, host) = runs.partition(there)
        DenseTiming(timing, "bridge", true) {
          if host.nonEmpty then backend.read(q, 0, queries)
          backend.read(k, 0, keys)
          backend.read(v, 0, values)
        }
        if host.nonEmpty then
          DenseTiming(timing, "host-other")(layers.projected(l, n, placed(host), fixed && card.isEmpty, queries, keys, values, result))
          DenseTiming(timing, "bridge", true)(backend.write(out, result, result.length))
        if card.nonEmpty then
          DenseTiming(timing, "host-other")(layers.keep(l, placed(card), keys, values))
          DenseTiming(timing, "card-attention", true) {
            stack.attendOver(l, n, card.map(r => r.card -> rowsOf(walk, l, r)), Option.when(fixed)(runs.last.span), q, out)
          }

    private def rowsOf(walk: AnyRef, l: Int, run: Run): ForeignRows =
      val state = run.host.get
      val cache = state.cache
      ForeignRows(ForeignRows.Of(walk, l, state), cache.layout.layers(l).width, cache.layout.positions, packed,
        (first, count, keys, values) => DenseTiming(timing, "kv-copy")(CpuKvRows.copy(cache, l, first, count, keys, values)))

    /** The runs of a batch that attend on the card for layer `l`. The card has an attention
      * kernel for rows held elsewhere for these heads. The run is plain text of several rows,
      * and its cache holds every row the run sees: all the layer's rows, or for a layer with a
      * window, a ring that keeps the window of each of the run's rows. A single row, a token of
      * an answer, attends on the processor where its history is. The card would be handed that
      * whole history for it. If one run of a sequence here attends on the processor, every run of
      * that sequence does too, because they see each other.
      */
    private def there(l: Int, runs: Seq[Run]): Run => Boolean =
      val a = config.attention(l)
      def holds(r: Run)(layout: KvLayout) =
        val kept = layout.layers(l)
        kept.width > 0 && (kept.capacity == layout.positions || kept.capacity >= kept.window.toLong - 1 + r.span.n)
      def plain(r: Run) = r.span.n > 1 && r.span.causal && r.places.isEmpty && r.host.exists(h => holds(r)(h.cache.layout))
      val has =
        backend.overRows.exists(_.supports(Heads(config.heads, a.kvHeads, a.headDim, a.window), config.attentionSoftCap, packed))
      val staying = if has then runs.filterNot(plain).flatMap(_.host).toSet else Set.empty[DenseState]
      r => has && plain(r) && !r.host.exists(staying)

    /** The attention of the layers that project on the card, each run where `there` says. One pass
      * owns the host arrays they use. Only its identity goes to the cache of rows on the card, so
      * the cache cannot keep the arrays.
      */
    def bridges =
      val held = mutable.Map.empty[BridgeShape, Bridge]
      val walk = new Object
      (l: Int, n: Int, runs: Seq[Run], fixed: Boolean) =>
        val a = config.attention(l)
        val shape = new BridgeShape(n, config.heads * a.headDim, a.kvHeads * a.headDim)
        val bridge = held.getOrElseUpdate(shape, Bridge(shape.rows, shape.qWidth, shape.kvWidth))
        bridge.attend(l, runs, fixed, there(l, runs), walk)

  private final case class CardBatch(start: Int, count: Int, runs: Seq[Run], batch: stack.Batch, following: Option[Int])

  /** Runs the layers over the `n` rows of `embedded` and leaves the residual stream in `x`.
    * What `x` held before does not count, unless `embedded` is empty; then the rows are already
    * there. A pass that is whole on the card is handed to the device before anything else, so
    * `built`, the caller's runs, is made while the device works. A split writes what its host
    * layers left (`enter`).
    */
  def apply(x: Buf, embedded: Array[Float], n: Int, built: => Seq[Run], fixed: Boolean, token: Int => Option[Int],
      addition: Int => Option[Array[Float]], tap: Option[Int => Unit], decode: Boolean = false, ngramRows: => Array[Int] = Array.emptyIntArray,
      steer: Option[LensSteering.Prepared] = None): Unit =
    // This write lets the device begin a pass that was launched early. The host builds the runs while it works.
    if placement.isEmpty && embedded.nonEmpty then backend.write(x, embedded, n * dim)
    val runs = built
    // A recurrent check hands both devices one run, with the rows where each must keep a state.
    val attention = if !decode || hostStates.nonEmpty then runs else runs.flatMap { r =>
      (r.span.row0 until r.span.row0 + r.span.n).flatMap(i => r.within(i, 1).map(one => one.copy(span = one.span.copy(row0 = i))))
    }
    val chunks = Batches(n, maxBatch, attention.map(_.span))
    val streaming = stage.exists(_.prefers(if decode then 1 else n.min(maxPass)))
    val overlap = stage.filter(_ => !streaming && (n == 1 || decode)).toVector.flatMap(_.overlap)
    val bridge = prefix.filter(_ => streaming || overlap.nonEmpty).map(_.bridges)
    def inside(start: Int, count: Int) = if count == n then attention else attention.flatMap(_.within(start, count))

    lazy val residual = new Array[Float](Sizes.elements(n, dim))
    def processor(host: HostLayers, l: Int): Unit =
      for (start, count) <- chunks do DenseTiming(timing, "host-other")(host.run(l, embedded, n, start, count, inside(start, count), fixed))
      addition(l).foreach(extra => scallama.loop(n * dim)(i => embedded(i) += extra(i)))
      steer.foreach(_.onHost(l, embedded, n))
      tap.foreach { visit => backend.write(x, embedded, n * dim); visit(l) }

    // In a pass longer than `maxPass`, a batch multiplies as in a pass of only its `maxPass`
    // rows. Then a replay from a complete pass repeats every product (SUO-R2-001).
    lazy val cardBatches = chunks.map { (start, count) =>
      val runs = inside(start, count)
      val following = Option.when(n > maxPass)(chunks.count((from, _) => from / maxPass == start / maxPass))
      new CardBatch(start, count, runs, stack.Batch(runs.map(_.card), fixed, Option.when(count < n)(start)), following)
    }
    val activeReader = reader.filter(r => !r.singleSequenceOnly || LayerReader.solo && runs.forall(_.cache == runs.head.cache))
    def cardLayer(l: Int): Unit =
      if l <= first then stage.foreach(s => DenseTiming(timing, "stage-wait", true)(s.select(l)))
      activeReader.foreach(LayerReader.reading(_)(_.before(l, n)))
      val extra = addition(l)
      for chunk <- cardBatches do
        val start = chunk.start
        val count = chunk.count
        // A batch of a pass that has several batches works on its rows where they are, or on a
        // copy of them where a backend cannot name a part of a buffer.
        val inPlace = Option.when(n != count)(backend.within(x, start * dim, count * dim)).flatten
        val to = if n == count then x else inPlace.getOrElse(part)
        if n != count && inPlace.isEmpty then backend.copy(x, start * dim, to, 0, count * dim)
        val attend = if l >= first then None else bridge.map(_(l, count, chunk.runs, fixed))
        def multiply() = stack(l, to, count, chunk.batch, attend, None)
        DenseTiming(timing, if l < first then "staged-card" else "resident-card", true)(
          chunk.following.fold(multiply())(backend.repeating(_)(multiply())))
        extra.foreach { values =>
          backend.write(stack.h, if start == 0 then values else values.slice(start * dim, (start + count) * dim), count * dim)
          backend.add(to, stack.h, count * dim)
        }
        steer.foreach(_.onDevice(l, backend, to, stack.h, count))
        if n != count && inPlace.isEmpty then backend.copy(to, 0, x, start * dim, count * dim)
      tap.foreach(_(l))
      activeReader.foreach(LayerReader.reading(_)(_.after(l, n)))
    def enter(): Unit =
      // A split enters with the rows left by its host layers, once per overlap group.
      if placement.nonEmpty then DenseTiming(timing, "residual")(backend.write(x, embedded, n * dim))
      stack.begin(x, n, token, ngramRows)

    backend.repeating(chunks.size) {
      for host <- prefix if !streaming do
        val after = overlap.foldLeft(0) { (start, layer) =>
          stage.foreach(_.prefetch(layer))
          (start until layer).foreach(processor(host, _))
          DenseTiming(timing, "stage-wait", true)(())
          enter()
          cardLayer(layer)
          if layer + 1 < first then
            DenseTiming(timing, "residual")(backend.read(x, 0, residual))
            System.arraycopy(residual, 0, embedded, 0, n * dim)
          layer + 1
        }
        if overlap.nonEmpty && first < config.layers then stage.foreach(_.prefetch(first))
        (after until first).foreach(processor(host, _))
      if !overlap.lastOption.contains(first - 1) then
        if overlap.nonEmpty then DenseTiming(timing, "stage-wait", true)(())
        enter()
      for l <- (if streaming then 0 else first) until config.layers do cardLayer(l)
    }

private final case class BridgeShape(rows: Int, qWidth: Int, kvWidth: Int)

/** Full host layers acquire private pages on demand, and can also share a committed prefix.
  * Windowed host layers keep the reference backend's growing rings. The session thread
  * reserves pages before the pass and releases them on rewind or close.
  */
private[model] final class DenseState(p: DensePlacement, full: Int => KvLayout, context: Int, initialPositions: Int, sharing: Boolean = false):
  private val cpu = p.processor
  private def layout(n: Int) = full(n).keeping(_ < p.count)
  // A pair of resident ranges has the same cache policy on both devices. The CPU
  // layers of a partly offloaded model still take pages as the conversation grows.
  private val paged = if p.residentPair then sharing else !layout(context).compact
  private val keys = SessionCache[cpu.type](cpu, layout, context, paged, if p.residentPair then context else initialPositions,
    mayAllocate = Some(l => p.readHostRoom(cpu.kvCacheBytes(l))))(None)
  def cache: CpuBackend.Kv = keys.cache
  def residentPair: Boolean = p.residentPair
  private val pageBytes = if paged then cpu.kvCacheBytes(KvLayout.dense(KvPages.BlockSize, layout(context).layers.map(_.width))) else 0L

  // Pages are acquired while the scheduler checks this slot on its own. Another slot
  // in the same pass then sees the remaining headroom. Most appends reuse a page.
  def room: (Long, Int) => Boolean =
    lazy val fits = p.readHostRoom
    val affordable = Some((l: KvLayout) => fits(cpu.kvCacheBytes(l)))
    (end, written) =>
      // Both private caches hold the full context. The last cache has already
      // made room in both, including any cut behind the retained rows.
      if p.residentPair && !paged then true
      else if !keys.room(end, written, affordable) then false
      else cache.paging match
        case None => true
        case Some(pages) =>
          val fresh = pages.table.needed(written, end.toInt)
          if fresh != 0 && !fits(fresh * pageBytes) then false
          else
            cpu.prepareKvAppend(cache, written, end.toInt)
            true
  def reach(end: Long): Int = cache.paging.fold(keys.reach(end))(p => (p.table.pages.size * KvPages.BlockSize).min(context))
  export keys.lacking
  def prepare(from: Int, until: Int): Unit =
    if paged && !room(until, from) then throw ContextOverflow(until, from)
  def truncate(n: Int): Unit = if paged then cpu.truncateKv(cache, n)
  def borrow(source: DenseState, n: Int): Unit =
    require(paged && source.paged, "windowed host KV cannot borrow prefix pages")
    cpu.shareKvPrefix(source.cache, cache, n)
  def release(): Unit = keys.release()
