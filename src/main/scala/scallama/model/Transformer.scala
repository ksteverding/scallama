package scallama.model

import scallama.Sizes
import scallama.{loop, runs, Run, Top}
import scallama.backend.{AxisPositions, Backend, KeptAfter, KvLayout, KvPages, MeasureMode, Span, StablePass}
import scallama.gguf.GgufFile
import scala.collection.mutable
import scala.util.chaining.*

/** A decoder-only transformer bound to one backend. It has pre-norm, grouped-query attention
  * with rotary positions, optional per-head query and key normalization, and a gated
  * feed-forward. Its parameters, and what a model family adds to the common layer, are in
  * [[Weights]].
  *
  * @param maxBatch   largest number of rows that go through a layer together. Large batches
  *                   matter for prompts: quantized weights are decoded once per batch and
  *                   product, so fewer, larger batches spend less time decoding.
  * @param longPasses whether a pass may hold several batches (see `maxPass`). It may unless
  *                   this says otherwise or the model cannot.
  */
final class Transformer private[model] (val backend: Backend, private[model] val gguf: GgufFile, requested: Int, longPasses: Option[Boolean], private[scallama] val placement: Option[DensePlacement], positions: Int):
  def this(backend: Backend, gguf: GgufFile, maxBatch: Int = Transformer.DefaultBatch, longPasses: Option[Boolean] = None, @scala.annotation.unroll positions: Int = 0) =
    this(backend, gguf, maxBatch, longPasses, backend.densePlacement(gguf), positions)
  val maxBatch: Int = placement.fold(requested)(p => requested.min(p.batch))
  import backend.Buf
  import Transformer.MaxLogitRows

  val config: ModelConfig = ModelConfig.fromGguf(gguf)
  import config.*

  /** The largest number of rows evaluated in one pass. A pass with more than `maxBatch` rows
    * goes through each layer batch by batch before the next layer starts. A backend can
    * therefore prepare a layer's weights once for the whole pass: it decodes quantized
    * weights for the first batch and keeps them for the others, and in an expert model it
    * fetches the experts once. The batches of an expert model need nearly every expert of a
    * layer. A model with an input for every layer makes those inputs for the whole pass at
    * once, so its passes are one batch. A model of several streams keeps all streams for
    * every row of a pass, so its passes are longer only where experts have to be fetched. Its
    * passes hold one batch at first and become longer once part of its experts stays off the
    * device (`lengthenPasses`). When all experts fit, the memory is theirs and the context's.
    */
  private val longest = Transformer.passRows(config, maxBatch, longPasses.getOrElse(true))
  private val atFirst = if longPasses.isEmpty && config.streams.nonEmpty && placement.isEmpty then maxBatch else longest

  private val first = placement.fold(0)(_.count)
  private def residentPair: Boolean = placement.exists(_.residentPair)
  private val weights = Weights[backend.type](backend, gguf, config, placement.fold(0)(_.firstCardWeight), positions = positions)
  import weights.outNorm
  private val output = weights.output

  /** Lets the backend choose how to multiply the weights and compute attention. The layer
    * weights are used for passes of up to `maxPass` rows. The output projection is used for
    * one row for each of `sequences` sequences, and attention looks back on up to `positions`
    * positions.
    */
  def calibrate(sequences: Int, positions: Int, measuring: MeasureMode = MeasureMode.AsKept): Unit =
    def card(): Unit = calibrateProducts(sequences, measuring)(positions)
    placement.fold(card())(_.calibrate(this, positions)(card()))

  /** Measures the products now and returns a function that measures attention for the final
    * context length of a slot.
    */
  private[scallama] def calibrateProducts(sequences: Int, measuring: MeasureMode): Int => Unit =
    val width = if placement.isDefined then maxBatch else atFirst
    backend.calibrate(weights.batched(first).map(_.map(_ -> width)) :+ Seq(output -> sequences), measuring)
    length => backend.calibrateAttention(attentionShapes, length, maxBatch)

  private[model] val stack = Layers[backend.type](weights, config, maxBatch, atFirst)
  private[scallama] def predictor(limit: Int, fit: Int => Int = identity): NextToken[backend.type] = NextToken[backend.type](stack, gguf, config, maxPass, limit, fit)
  private[model] val layerPass = LayerPass[backend.type](stack, config, gguf, maxBatch, atFirst, placement, positions, longest)
  export layerPass.{maxPass, promptRows, trimResidual, lengthenPasses, longerPassBytes}
  private val results = PassOutput[backend.type](stack, config, atFirst, placement.flatMap(_.timing))
  import results.{last, logits}
  /** The final states of a batch, rows of `dim`: what the decision head reads. */
  private lazy val headRows: Buf        = backend.alloc(Sizes.elements(maxBatch, dim))
  import layerPass.{embedHost, x}

  /** What a sequence of so many positions keeps of each layer. */
  private[scallama] val layout = SessionCache.layout(config, maxBatch, atFirst)
  private def cardLayout(n: Int): KvLayout = if first == 0 then layout(n) else layout(n).keeping(_ >= first)

  /** A sequence being decoded. It holds the sequence's key/value cache, which takes more
    * memory as the sequence grows (`SessionCache`), and the inputs evaluated so far.
    */
  final class Session private[Transformer] (val contextSize: Int, private[model] val paged: Boolean, initialPositions: Int, cuts: Boolean, pages: Boolean, initialHostPositions: Int, pageHostBytes: Long, bound: Option[KvLayout => Boolean], drafts: Option[Int => Boolean]) extends AutoCloseable:
    /** The layout of the whole context. The history and a rewind use it. It stays the same
      * at every size the cache has on the way to that context.
      */
    private[Transformer] val storage = layout(contextSize)
    private[scallama] val history = SessionHistory(storage, places = config.memory.isDefined)
    private[model] def vocabulary: Int = vocabSize
    private[scallama] def splitDraft = placement.flatMap(_.draft)
    // The sequence's cache. The model's tests reach into it (`SessionCache.place`).
    // A model whose layers borrow keys has no pool of pages, because the queries of those
    // layers choose nothing.
    private[model] val keys: SessionCache[backend.type] = SessionCache[backend.type](backend, cardLayout, contextSize, paged, initialPositions, pages && attention.forall(_.borrowed.isEmpty), trainedContext, pageHostBytes,
      mayAllocate = bound, gives = bound.isDefined, shapes = attentionShapes, blockBoundary = history.blockBoundary, beside = () => recurrentState)(layerPass.rotation(this, cuts && !paged))
    private[model] def cache: backend.KvCache = keys.cache
    private[model] val host = placement.map(DenseState(_, layout, contextSize, initialHostPositions, paged))
    private val released = new java.util.concurrent.atomic.AtomicBoolean(false)
    private[model] val damaged = new java.util.concurrent.atomic.AtomicBoolean(false)
    private[Transformer] val stateOwner = new Object
    private[Transformer] def checkOpen(): Unit =
      if released.get() || damaged.get() then throw IllegalStateException("the session has been closed or could not be repaired")
    override def close(): Unit = release()
    /** Releases everything the session owns in separate steps. A failure does not stop the
      * next step from running. The first failure is thrown after all steps.
      */
    private[scallama] def release(): Unit =
      if released.compareAndSet(false, true) then
        scallama.backend.Closing.inOrder(() => host.foreach(_.release()), () => recurrentState.release(), () => keys.release())
    /** Whether the session can still be used after a repair. */
    private[scallama] def usable: Boolean = !released.get() && !damaged.get() && keys.usable
    // What the cache does for a sequence that outgrows it, and what it has memory for now.
    export keys.{cutAway, slides, keep, passRoom, plan, pool, row, positions as reservedPositions}
    def makePool(pages: Int, written: Int): Unit =
      checkOpen()
      keys.makePool(pages, written)
    /** What the layers of linear attention remember of the sequence, and copies of that state
      * as it was at each mark, in order. These are the marks where such a model can go back.
      */
    private[model] val recurrentState = LayerMemory[backend.type](backend, config, contextSize, keys.positions)(Some(storage -> (() => keys.cache)), layerPass.hostStates)
    private[scallama] def reserveMarks(): Unit = recurrentState.reserveMarks()
    private[Transformer] def memory = recurrentState.live
    /** For models with positions on several axes: where each evaluated input is. */
    private[model] val places  = mutable.ArrayBuffer.empty[InputPosition]
    private[Transformer] val out     = new Array[Float](vocabSize)
    // A session retains one extra vocabulary row for each verification output it has needed.
    private val extraLogits = mutable.Map.empty[Int, Array[Float]]
    private[model] def extraLogitRows: Int = extraLogits.size
    private[Transformer] def outs(i: Int): Array[Float] = extraLogits.getOrElseUpdate(i, new Array[Float](vocabSize))

    def position: Int = history.length

    /** Leaves `inputs` unread. They are part of the sequence but not part of its cache
      * (`SessionCache.plan`).
      */
    private[scallama] def skip(inputs: Array[Input]): Unit =
      keys.skip(inputs.length, position); history.append(inputs)

    private[scallama] def savePromptOutput(row: Array[Float] | Top, width: Int): Array[Float] | Top = history.saveOutput(row, width, vocabSize)

    private[scallama] def promptOutput(prompt: Array[Input], width: Int): Option[Array[Float] | Top] = history.outputAt(prompt.length, width).filter(_ => commonPrefix(prompt) == prompt.length)

    /** Drops the suffix and returns the length of the prefix that can be resumed. An evicted
      * window restarts at zero. A cut inside a bidirectional block restarts at its start. A
      * recurrent model restores the last mark at or before the cut, or restarts at zero.
      */
    def truncate(keep: Int): Int =
      checkOpen()
      val left = memory.fold(history.reachable(keep)) { _ =>
        if keep >= position then position else { recurrentState.keepMarks(keep); recurrentState.windBack().position }
      }
      val winded = keys.windBack(left); if !keys.usable then throw new IllegalStateException("the sequence's cache could not be made anew")
      // A cache that had to begin anew also winds back the memory of linear attention.
      try keepPrefix(if winded.position < left && memory.nonEmpty then { recurrentState.keepMarks(winded.position); recurrentState.windBack() } else winded) finally settle()

    private def keepPrefix(wound: WoundBack): Int =
      val left = wound.position
      // Releasing a page may fail after its mapping has already been removed.
      history.truncate(left); places.takeInPlace(left)
      host.foreach(_.truncate(left))
      if paged then backend.truncateKv(cache, left)
      left

    /** Marks the proposals of a check as decided, so the lender gets the states of its rows back. */
    private def settle(): Unit = if recurrentState.undecided then { recurrentState.restore(); recurrentState.settle(); layerPass.checks.decided() }

    /** A pass that failed has no effect, and neither has the check it made. The lender gets
      * the states of its rows back.
      */
    private[model] def rewindToMark(): Unit = { recurrentState.settle(); layerPass.checks.decided(); keepPrefix(recurrentState.windBack()): Unit }

    private[scallama] def failedPass(): Unit =
      host.foreach(_.truncate(position))
      history.invalidatePrompt()
      // The first pass can already have changed the memory at the recorded position zero.
      // Queue the repair instead of asking a failing device to do more work in the handler.
      if memory.isDefined then rewindToMark()
      // Neither a ring nor a pair that removed middle rows can undo an overwrite.
      else if storage.compact || residentPair && cutAway > 0 then keepPrefix(keys.windBack(0)): Unit
      else if paged then backend.truncateKv(cache, position)

    /** Saves a checkpoint of the recurrent state at the current position. When there are more
      * than `MaxMarks` checkpoints, the first ones stay, because other sequences most often
      * share them, and the latest ones stay too.
      */
    def mark(): Unit =
      checkOpen()
      recurrentState.mark(position, history)

    private[scallama] def canCheckPair: Boolean = maxPass >= 2 && (config.memory.isEmpty || backend.keepsAfter) && config.indexer.forall(_.exactUntil != position + 1)

    private[scallama] def checkPair[A](tokens: Array[Int], k: Int = 1, decode: Boolean = true)(decide: IndexedSeq[Top] => A): A =
      require(tokens.length == 2 && canCheckPair, "a prediction needs two rows using the same attention path")
      val scores = verifyRows(tokens, decode, Vector(KeptAfter(1, recurrentState.spareState)), Some(k))((_, n) => backend.top(logits, n, vocabSize, k.min(vocabSize)))
      try decide(scores) finally settle()

    export history.{commonPrefix, fixedPrefix, certify as certifyPrefix, forgetOutput as forgetPromptOutput}

    /** Attach a committed, page-aligned text prefix matched by the scheduler. */
    private[scallama] def borrow(source: Session, prompt: Array[Input], tokens: Int): Unit =
      require(paged && source.paged && tokens <= source.position && tokens <= prompt.length && tokens % KvPages.BlockSize == 0)
      history.truncate(0)
      places.clear()
      for target <- host; other <- source.host do target.borrow(other, tokens)
      backend.shareKvPrefix(source.cache, cache, tokens)
      history.append(prompt.take(tokens))
      certifyPrefix(source.fixedPrefix.min(tokens))
      places ++= source.places.take(tokens)

    private[scallama] val capacity = SessionRoom(keys, host, history, contextSize, paged, drafts)
    private[scallama] def room(n: Int): Boolean = capacity.room(n)
    private[scallama] def overflow(n: Int): Option[ContextOverflow] =
      checkOpen()
      capacity.overflow(n)
    private[scallama] def reserveAppend(n: Int): Unit = capacity.reserveAppend(n)

    /** Evaluates `inputs` after the current position. Returns the logits that follow the last
      * input. The next call reuses the returned array.
      */
    def eval(inputs: Array[Input], sources: Sources = Sources.none): Array[Float] =
      require(inputs.nonEmpty, "eval needs at least one input")
      wholeBatch(inputs.length)
      overflow(inputs.length).foreach(throw _)
      val media = layerPass.residualRows > maxPass && inputs.length > maxPass && inputs.exists(!_.isToken)
      val passes = Input.passes(inputs, remaining => if media then maxPass else promptRows(remaining))
      passes.foreach(pass => evalTogether(Seq(this -> pass), sources))
      out

    /** The model's state after the final normalization, for the input that `eval` read last.
      * The logits were made from this state, and a voice speaks from it.
      */
    def lastState: Array[Float] =
      checkOpen()
      results.lastOf(stateOwner)

    /** Evaluates `inputs` after the current position. Returns the model's state after the
      * final normalization at each input. The rows have width `dim`, or the width of the
      * model's own projection if `projected`. Embeddings are pooled from these states, and
      * decision heads read them.
      */
    def states(inputs: Array[Input], projected: Boolean = false): Array[Float] =
      require(inputs.nonEmpty, "states needs at least one input")
      overflow(inputs.length).foreach(throw _)
      // Use a long pass where one is allowed. The projection takes the rows of one batch. A
      // model that is not causal has to see a whole text in one pass.
      val most = if projected || !causal then maxBatch else maxPass
      if config.wholeText && inputs.length > maxBatch then
        require(position == 0, "a Gemma embedding reads the whole text from position zero")
        evaluated(Seq(Part(this, inputs, 0, Sources.none)))(layerPass.textStates(x, inputs, projected, cache, host))
      else
        Input.passes(inputs, _ => most).map(pass => statesOf(this, pass, projected)).reduce(_ ++ _)

    /** Evaluates `text` and then `question` after the current position, and saves a mark
      * between them. It does this in one pass where that is possible (`MarkedPrompt`). It
      * returns the logits that follow the last input.
      */
    def evalMarking(text: Array[Input], question: Array[Input]): Array[Float] = MarkedPrompt.logits(Transformer.this)(this, text, question)

    /** The same as `evalMarking`, and also the model's projected state at each input of `question` (`states`). */
    def statesMarking(text: Array[Input], question: Array[Input]): Array[Float] = MarkedPrompt.states(Transformer.this)(this, text, question)

    /** One-shot embeddings can recycle independent layers' KV once their queries finish. */
    private[scallama] def embedding(inputs: Array[Input], pooling: Pooling): Array[Float] =
      checkOpen()
      val projected = config.pooling.isDefined && config.projected.isDefined
      val rows = if config.wholeText && inputs.length > maxBatch && placement.isEmpty then layerPass.whole.independent(x, inputs, projected)
        else states(inputs, projected)
      pooling(rows, config.projected.filter(_ => projected).getOrElse(dim))

    /** Evaluates `inputs` from the beginning with the model's own decision head for questions
      * of kind `kind`, and returns the head's score for each row in `rows`.
      */
    def headScores(inputs: Array[Input], kind: Int, rows: Seq[Int], sources: Sources = Sources.none): Seq[Double] =
      overflow(inputs.length).foreach(throw _)
      headScoresOf(this, inputs, kind, rows, sources)

    /** Evaluates from the beginning a prompt that holds every question and option, and
      * returns the score that the model's joint head gives each option.
      */
    def jointScores(tokens: Array[Int], questions: Seq[Asked], options: Seq[Offered]): Seq[Double] =
      jointScoresOf(this, tokens, questions, options)

    /** Evaluates `tokens` (at most [[Transformer.MaxLogitRows]]) after the current position.
      * Returns the logits that follow each token. The next call reuses the arrays.
      */
    def evalEach(tokens: Array[Int]): IndexedSeq[Array[Float]] =
      verifyRows(tokens, false)((first, count) => (0 until count).map(i => readLogits(i, outs(first + i))))

    private[scallama] def evalEachTop(tokens: Array[Int], k: Int, decode: Boolean = false): IndexedSeq[Top] =
      verifyRows(tokens, decode, top = Some(k))((_, count) => backend.top(logits, count, vocabSize, Math.min(k, vocabSize)))

    private[model] def decodeEach(tokens: Array[Int]): IndexedSeq[Array[Float]] =
      verifyRows(tokens, true)((first, count) => (0 until count).map(i => readLogits(i, outs(first + i))))

    private def wholeBatch(n: Int): Unit =
      require(causal || (position == 0 && n <= maxBatch), "a model that is not causal reads a text in one batch")

    private[Transformer] def repair(error: Throwable)(work: => Unit): Unit =
      try work
      catch case scala.util.control.NonFatal(cleanup) =>
        damaged.set(true)
        if cleanup ne error then error.addSuppressed(cleanup)

    private def verifyRows[A](tokens: Array[Int], decode: Boolean, lent: Vector[KeptAfter[backend.Memory]] = Vector.empty, top: Option[Int] = None)(read: (Int, Int) => IndexedSeq[A]): IndexedSeq[A] =
      val n = tokens.length
      require(n >= 1 && n <= MaxLogitRows, s"evalEach takes 1 to $MaxLogitRows tokens")
      wholeBatch(n)
      overflow(n).foreach(throw _)
      val start = position
      def chunks(): IndexedSeq[A] =
        try
          val rows = (0 until n by maxPass).flatMap { first =>
            val chunk = if n <= maxPass then tokens else tokens.slice(first, first + maxPass)
            val parts = Seq(Part(this, Input.tokens(chunk), 0, Sources.none, lent = lent))
            evaluated(parts, decode, checked = lent.nonEmpty, retryable = true) {
              top.foreach(k => backend.claimTop(vocabSize, k.min(vocabSize)))
              forward(parts, decode = decode && placement.isDefined)
              results.project(x, chunk.indices)
              if n > maxPass then results.saveChunk(first, chunk.length)
              read(first, chunk.length)
            }
          }
          if n > maxPass then results.finishChunks(n)
          results.publish(stateOwner, n)
          rows
        catch
          case scallama.backend.MemoryFault.Terminal(error) => throw error
          case error if layerPass.repairable(error) =>
            repair(error)(layerPass.failedVerification(this, start, chunked = n > maxPass))
            throw error
      if residentPair && paged && n > maxPass then LayerSplit.preservingTail(this)(chunks()) else chunks()

  /** What an assistant reads from its target (`Assisting`). These are the final normalized
    * states of the rows whose logits the previous pass produced, in order, and the embedding
    * of a token.
    */
  private[model] def finalStates: Buf = last
  private[model] def embedding(token: Int, into: Array[Float], at: Int): Unit = weights.embed(token, into, at)

  /** Bytes of key/value cache a session of `contextSize` positions occupies. */
  def cacheBytes(contextSize: Int): Long = backend.kvCacheBytes(cardLayout(Math.min(contextSize, trainedContext)))

  private[scallama] val canSharePrefixes: Boolean = first < layers && backend.supportsPagedKv && config.allowsSharedKv

  private[scallama] def firstPositions: Int = placement.fold(if backend.expertsBorrow then SessionCache.Small else SessionCache.First)(_ => SessionCache.initial(maxBatch))
  def newSession(contextSize: Int = scallama.EngineOptions.DefaultContext): Session = newSession(contextSize, paged = false, firstPositions, cuts = false, pages = false)

  private val oneAxis = new Array[Int](config.attention.map(_.headDim).max / 2)

  /** @param first how many positions the cache has memory for at first, where the backend can
    *              enlarge it
    * @param cuts  whether the sequence may continue beyond its cache where the model allows it
    * @param pages whether such a sequence keeps what it cannot hold in a pool of pages outside
    *              the cache instead of forgetting it, where the model allows it (`SessionCache`)
    */
  private[scallama] def newSession(contextSize: Int, paged: Boolean, first: Int, cuts: Boolean, pages: Boolean): Session = newSession(contextSize, paged, first, cuts, pages, first)

  private[scallama] def newSession(contextSize: Int, paged: Boolean, first: Int, cuts: Boolean, pages: Boolean, hostFirst: Int): Session = newSession(contextSize, paged, first, cuts, pages, hostFirst, SessionCache.hostBytes)

  private[scallama] def newSession(contextSize: Int, paged: Boolean, first: Int, cuts: Boolean, pages: Boolean, hostFirst: Int, pageHostBytes: Long): Session = newSession(contextSize, paged, first, cuts, pages, hostFirst, pageHostBytes, None, None)

  /** @param bound  where the sequences share one memory. It is asked for every size before a
    *               cache is made in one piece of that memory or an existing cache is made
    *               larger, the largest size first (`SessionCache`). Such a cache gives back
    *               what it does not use
    * @param drafts also where the sequences share one memory: asked before the sequence
    *               takes the rows of a draft (`SessionRoom`)
    */
  private[scallama] def newSession(contextSize: Int, paged: Boolean, first: Int, cuts: Boolean, pages: Boolean, hostFirst: Int, pageHostBytes: Long, bound: Option[KvLayout => Boolean], drafts: Option[Int => Boolean]): Session = backend.allocatingState:
    require(!paged || canSharePrefixes, "shared KV pages require unrestricted causal attention")
    Session(layerPass.sessionCapacity(contextSize), paged, layerPass.initialPositions(first), cuts, pages, hostFirst, pageHostBytes, bound, drafts)

  private[scallama] def physicalKvBytes(sessions: Seq[Session]): Long =
    backend.physicalKvBytes(sessions.map(_.cache))

  /** Advances several sequences in one pass: each session evaluates its inputs after its
    * current position. Returns, for each sequence, the logits that follow its last input. Each
    * array belongs to its session, and that session's next evaluation reuses it.
    *
    * A pass holds at most `maxPass` rows across [[Transformer.MaxLogitRows]] sequences, or the
    * admitted residual of a single staged prompt. Rows of a source are looked up in `sources`.
    * The rows of a source that is not read in order have to be in the pass together (see
    * [[Input.passLength]]).
    *
    * `meanwhile` runs once, at the beginning, for work that the caller has to do and that the
    * pass does not wait for. Where the device is given the pass before the host goes through
    * it here, that work runs while the device works (`Backend.launchEarly`). `coming` (of
    * `evalRows`) is what sequences read in their next pass, as far as the caller knows it.
    * The host looks into it while the device works.
    */
  def evalTogether(parts: Seq[(Session, Array[Input])], sources: Sources = Sources.none, meanwhile: () => Unit = () => ()): IndexedSeq[Array[Float]] =
    pass(parts, _ => sources, None, meanwhile)(readAll(parts))

  private def readAll(parts: Seq[(Session, Array[Input])]): IndexedSeq[Array[Float]] =
    parts.indices.map(i => readLogits(i, parts(i)(0).out))

  /** The same pass, but only the `k` largest logits that follow the last input of each
    * sequence are wanted. A token is sampled from these when it is sampled from the few most
    * likely. A backend with a device leaves the other logits there. For a small model,
    * reading all of them would take a good part of the time between two tokens.
    */
  def evalTogetherTop(parts: Seq[(Session, Array[Input])], sources: Sources, k: Int, meanwhile: () => Unit = () => ()): IndexedSeq[Top] =
    pass(parts, _ => sources, Some(k), meanwhile)(backend.top(logits, parts.length, vocabSize, k.min(vocabSize)))

  /** The same pass, but asked about more than the last input of a sequence. It returns what
    * follows each of the last `asked(i)` inputs of sequence `i`, at most
    * [[Transformer.MaxLogitRows]] in all. The result is the `k` largest logits, or all of them
    * without `k`, in arrays that belong to the session and are reused. This is how tokens
    * drafted for several sequences are checked together. With one asked for each sequence,
    * it is `evalTogether` or `evalTogetherTop`.
    */
  private[scallama] def evalTogetherEach(parts: Seq[(Session, Array[Input])], sources: Sources, asked: Seq[Int], k: Option[Int], meanwhile: () => Unit, retryable: Boolean = false, decode: Boolean = false): IndexedSeq[IndexedSeq[Array[Float] | Top]] =
    evalRows(parts, _ => sources, LogitRows(asked), k, meanwhile, retryable, decode, scheduled = false)

  private[scallama] def evalRows(parts: Seq[(Session, Array[Input])], sourcesForLane: Int => Sources, outputs: LogitRows, k: Option[Int], meanwhile: () => Unit, retryable: Boolean, decode: Boolean, scheduled: Boolean, coming: Seq[Array[Input]] = Nil): IndexedSeq[IndexedSeq[Array[Float] | Top]] =
    val asked = outputs.asked
    outputs.validate(parts)
    pass(parts, sourcesForLane, k, meanwhile, outputs = outputs, retryable = retryable, decode = decode, scheduled = scheduled, coming = coming) {
      val rows = k.fold[IndexedSeq[Array[Float] | Top]](parts.indices.flatMap { i =>
        // The last row uses the session's row for a step, as in `evalTogether`. The other rows
        // use arrays that only a draft check needs.
        (0 until asked(i)).map(j => readLogits(outputs.offsets(i) + j, if j == asked(i) - 1 then parts(i)(0).out else parts(i)(0).outs(j)))
      })(few => backend.top(logits, outputs.offsets.last, vocabSize, Math.min(few, vocabSize)))
      outputs.bySequence(rows)
    }

  private[scallama] def evalPromptBlock(parts: Seq[(Session, Array[Input])], rows: Int, few: Option[Int], meanwhile: () => Unit, scheduled: Boolean = false): IndexedSeq[Array[Float] | Top] =
    pass(parts, _ => Sources.none, few, meanwhile, rows, scheduled = scheduled) {
      few.fold[IndexedSeq[Array[Float] | Top]](readAll(parts))(k => backend.top(logits, parts.size, vocabSize, k.min(vocabSize)))
    }

  /** Runs the pass. It leaves the logits that follow the last input of each sequence in
    * `logits` and returns what `read` makes of them: all of them, or the requested few.
    *
    * The steps of a generation have one input for each sequence and repeat with nothing
    * changed but the position. A backend may give its device such a pass whole before the
    * host goes through it here (`Backend.launchEarly`), at the price of going through it twice
    * now and then. This is safe because a step writes only what the same step writes again:
    * its rows of the stream, and keys and values after the end of the cache. A session
    * counts those as written only afterwards. With shared pages, the keys and values go into
    * a page that is the session's alone: a page it shares is copied before the pass. Layers
    * that keep a memory change it as they go, so the backend copies it before such a pass and
    * puts it back if the pass comes otherwise. That pays where the memory is only the last
    * inputs of convolutions (LFM, Inkling 2). Copying the matrices of a recurrence costs more
    * than the host saves, so models that have them are not given to the device early.
    */
  private def pass[A](parts: Seq[(Session, Array[Input])], sourcesForLane: Int => Sources, top: Option[Int], meanwhile: () => Unit, fixedRows: Int = 0, outputs: LogitRows = LogitRows.last(0), retryable: Boolean = false, decode: Boolean = false, scheduled: Boolean = false, coming: Seq[Array[Input]] = Nil)(read: => A): A =
    require(parts.nonEmpty && parts.length <= MaxLogitRows, s"a pass takes 1 to $MaxLogitRows sequences")
    require(causal || parts.forall((session, _) => session.position == 0), "a model that is not causal reads a text in one pass")
    require(parts.forall(_(1).nonEmpty), "every sequence needs at least one input")
    require(parts.map(_(0)).distinct.length == parts.length, "a session can appear only once in a pass")
    this.layerPass.admit(parts.map(_(0).contextSize), outputs.checking)
    val firstRows = parts.scanLeft(0)((row, part) => row + part(1).length)
    val limit = if parts.size == 1 && !decode then this.layerPass.residualRows else maxPass
    require(firstRows.last <= limit, s"a pass holds at most $limit rows, got ${firstRows.last}")
    if !scheduled || outputs.checking then this.layerPass.checkBatch(parts, outputs, scheduled)
    val remembering = outputs.checking && config.memory.isDefined
    val lent = if remembering then this.layerPass.checks.lend(outputs.known, firstRows.last - 1 - outputs.known, parts.head._1.contextSize) else Vector.empty
    val placed = parts.indices.map { i =>
      val (session, inputs) = parts(i)
      Part(session, inputs, firstRows(i), sourcesForLane(i), reserved = outputs.reserved(i, scheduled), lent = lent)
    }
    // A pass that checks drafts is a step with several rows. The work that the caller does
    // meanwhile runs after the launches, while the device works. This is as when a step is
    // launched early, before the host reaches it.
    def walk(): A =
      forward(placed, fixedRows, decode = decode && placement.isDefined)
      val ends = firstRows.tail.map(_ - 1)
      results.projectLanes(x, ends, outputs.asked, fixedRows > 0)
      if outputs.checking then meanwhile()
      coming.foreach(stack.readAhead)
      read
    val steps  = first == 0 && fixedRows == 0 && !outputs.checking && config.memory.forall(_.matrices == 0) && parts.forall((session, inputs) => session.cutAway == 0 && inputs.length == 1)
    evaluated(placed, decode, checked = remembering, retryable) {
      top.foreach(k => backend.claimTop(vocabSize, k.min(vocabSize)))
      if steps then backend.launchEarly(top.fold(vocabSize)(_.min(vocabSize)), parts.map((session, _) => (session.cache, session.position)), meanwhile, parts.flatMap((session, _) => session.memory))(walk())
      else if outputs.checking && !remembering && retryable then VerificationShortage.attempt(this)(parts)(walk())
      else
        if !outputs.checking then meanwhile()
        if fixedRows > 0 then backend.stablePass(StablePass.Prefill)(walk()) else walk()
    }.tap(_ => parts.indices.foreach(i => results.publish(parts(i)(0).stateOwner, outputs.asked.lift(i).getOrElse(1))))

  /** @param checked   whether the rows belong to one sequence that remembers, and each row is
    *                  a step of its text
    * @param retryable whether a check that finds no memory leaves the sequence as it was, so
    *                  that a plain step can run
    */
  private[model] def evaluated[A](parts: Seq[Part], decode: Boolean = false, checked: Boolean = false, retryable: Boolean = false)(run: => A): A =
    parts.foreach(_.session.checkOpen())
    results.invalidate()
    if residentPair then LayerSplit.preserveShared(parts)(execute(parts, decode, checked, retryable)(run))
    else
      scallama.EmbeddingCancellation.check()
      execute(parts, decode, checked, retryable)(run)

  private def execute[A](parts: Seq[Part], decode: Boolean, checked: Boolean, retryable: Boolean)(run: => A): A =
    try
      parts.foreach { part =>
        if !part.reserved then part.session.reserveAppend(part.inputs.length)
        part.session.recurrentState.passing(part.session.position, part.inputs.length, part.session.history)
      }
      val result = placement match
        case _ if checked => VerificationShortage.check(backend, parts.head.session, parts.head.inputs.length, parts.head.session.recurrentState.lastMark, decode, retryable)(run)
        case None if !decode && !backend.needsExpertPass => run
        case None => backend.expertPass(parts.forall(_.inputs.length == 1))(if decode then backend.stableDecode(run) else run)
        case Some(split) => layerPass.placed(split, parts, decode)(run)
      parts.foreach(_.commit())
      result
    catch
      case scallama.backend.MemoryFault.Terminal(error) => throw error
      case recovered: VerificationShortage => throw recovered
      case error if layerPass.repairable(error) =>
        parts.foreach(p => p.session.repair(error)(p.session.failedPass()))
        throw error

  /** The model's state after the final normalization, for the last input of sequence `index`
    * in the previous pass. The logits were made from this state, and a voice speaks from it.
    */
  def stateOf(index: Int): Array[Float] = results.stateOf(index)

  /** The rows of one sequence in a pass: rows `row0` onwards of the activation buffers.
    *
    * @param lent   where the memory of the layers is left after some of the rows, in a pass
    *               that checks proposals
    * @param lead   for a model that reads a prompt as a whole, how many rows at its beginning
    *               are images or sound. They are read as one range that sees nothing of the
    *               words after it, while the words see all of it
    * @param marked how many of the inputs come before the sequence's mark, if there is one.
    *               The inputs before and after the mark are ranges of their own, and what
    *               the layers remember where they end is left in the memory of the mark
    */
  private[model] final class Part(val session: Session, val inputs: Array[Input], val row0: Int, val sources: Sources, lead: Int = 0, val reserved: Boolean = false, val lent: Vector[KeptAfter[backend.Memory]] = Vector.empty, marked: Int = 0):
    val places: IndexedSeq[InputPosition] = if ropeAxes.isEmpty then IndexedSeq.empty
      else InputPosition.of(inputs, sources, session.places.lastOption.getOrElse(InputPosition.Start), inputWidth)

    /** The ranges of rows that are evaluated in the same way. An image whose rows attend to
      * each other is one range. Everything between such images is one range too.
      */
    private def run(span: Span, places: Option[AxisPositions], tails: Option[ConvTails] = None) =
      def left = if marked > 0 && session.memory.isDefined && span.row0 + span.n == row0 + marked then Vector(KeptAfter(span.n, session.recurrentState.spareState)) else lent
      layerPass.Run(session.cache, session.memory, span, places, session.keys.choosing, session.host, tails, session.recurrentState.index, Indexing.firsts(config, span, session.places, this.places), left)
    def runs: Seq[layerPass.Run] =
      if lead > 0 then
        Seq(Run((), 0, lead), Run((), lead, inputs.length)).filter(s => s.until > s.from).map { s =>
          run(Span(row0 + s.from, s.until - s.from, session.position + s.from, causal = false), None)
        }
      else inputs.toIndexedSeq.map(_.block).runs.flatMap(_.cutAt(marked)).map { case Run(block, from, until) =>
        val span = Span(row0 + from, until - from, session.row(session.position + from), causal = block.isEmpty && causal,
          textEnd = Option.when(config.wholeText)(session.position + inputs.length))
        // Rows that are at their position on every axis need no positions of their own. Text
        // is like that until a picture comes before it.
        val here  = places.slice(from, until)
        val plain = here.indices.forall(t => here(t) == InputPosition.text(span.pos0 + t))
        // Rows of a sequence that was cut lie elsewhere in the cache than their positions say.
        run(span, ropeAxes.filterNot(_ => plain).map(axes => AxisPositions(here.flatMap(_.axes).toArray, axes)).orElse(
          Option.when(session.cutAway > 0)(AxisPositions(Array.tabulate(3 * span.n)(i => session.position + from + i / 3), oneAxis))),
          block.flatMap(_ => session.recurrentState.tails))
      }

    /** Records the pass in the session, once it has been computed. */
    def commit(): Unit =
      session.recurrentState.checkedFrom(session.position, lent)
      if marked > 0 then session.recurrentState.marked(session.position + marked, session.history)
      session.history.append(inputs)
      session.places ++= places

  /** Runs one pass over `inputs` that multiplies each row alike with however many other rows.
    * It marks the sequence behind the first `marked` inputs, if any. It returns what `read`
    * makes of the rows (`MarkedPrompt`).
    */
  private[model] def alikePass[A](session: Session, inputs: Array[Input], marked: Int)(read: => A): A =
    val placed = Seq(Part(session, inputs, 0, Sources.none, marked = marked))
    evaluated(placed) { backend.stablePass(StablePass.Alike)(forward(placed)); read }

  /** Whether all layers can multiply the rows alike, however many there are. */
  private[model] def multipliesAlike: Boolean = weights.multipliedAlike

  /** The logits of one row of the current pass, in the array of `session`. */
  private[model] def logitsOf(session: Session, row: Int): Array[Float] = { results.project(x, Seq(row)); readLogits(0, session.out) }

  /** One pass of one sequence, and the normalized residual stream of all its rows. */
  private def statesOf(session: Session, inputs: Array[Input], projected: Boolean): Array[Float] =
    require(inputs.length <= (if projected then maxBatch else maxPass), s"states are read from at most $maxPass rows at a time, $maxBatch with a projection")
    require(causal || (session.position == 0 && inputs.length <= maxBatch), "a model that is not causal reads a text in one batch")
    val n      = inputs.length
    val placed = Seq(Part(session, inputs, 0, Sources.none))
    evaluated(placed) {
      forward(placed)
      layerPass.whole.read(x, n, projected)
    }

  /** Runs one pass of one sequence through the model and its decision head for questions of
    * kind `kind`, and returns the head's score for each given row of the pass.
    */
  private def headScoresOf(session: Session, inputs: Array[Input], kind: Int, rows: Seq[Int], sources: Sources): Seq[Double] =
    val head = weights.head.getOrElse(throw IllegalStateException("a model without a decision head of its own"))
    require(inputs.length <= maxBatch && session.position == 0, "a decision head reads a whole text in one pass")
    val n    = inputs.length
    // Images and sound come first; the head reads the words alone.
    val lead  = inputs.indexWhere(_.isToken) match
      case -1    => n
      case first => first
    val part = Part(session, inputs, 0, sources, lead)
    evaluated(Seq(part)) {
      forward(Seq(part))
      outNorm.foreach(backend.rmsNorm(x, _, n, dim, normEps, x))
      val words = n - lead
      backend.copy(x, lead * dim, headRows, 0, words * dim)
      stack.head(headRows, words, Seq(stack.Run(session.cache, session.memory, Span(0, words, 0, causal = false), None)), kind)
      val states = new Array[Float](Sizes.elements(words, dim))
      backend.read(headRows, 0, states)
      rows.map(row => head.score(states, (row - lead) * dim))
    }

  /** The head of a model that decides all the questions of a prompt together, if this is one. */
  private val jointHead = Option.when(config.decision.exists(_.kind == DecisionKind.Clef))(JointHead[backend.type](backend, gguf, config, maxBatch))

  /** Runs one pass of one sequence over a prompt that holds every question and option, and
    * returns the score of every option.
    */
  private def jointScoresOf(session: Session, tokens: Array[Int], questions: Seq[Asked], options: Seq[Offered]): Seq[Double] =
    val head = jointHead.getOrElse(throw IllegalStateException("a model without a joint decision head"))
    head.scores({ session.truncate(0): Unit; session.states(Input.tokens(tokens)) }, tokens, questions, options)

  /** A pass of a lens ([[Lens]]). It evaluates `inputs` after the current position as `eval` does,
    * and reads the state at each of `taps`. `read` is given the logits after the last input, a tap, and
    * the logits that its state gives through the final normalization and the output projection, as if
    * that state were final. A Jacobian lens (`matrices`) first multiplies the state by the matrix of
    * its layer. The result is the logits after the last input, and what `read` made of the taps, in
    * their order.
    */
  private[model] def lensPass[A](session: Session, inputs: Array[Input], taps: IndexedSeq[LensTap], matrices: Option[JacobianLens] = None,
      residuals: Option[LensResiduals.Observe] = None, steering: Option[LensSteering.Prepared] = None)(read: (Array[Float], LensTap, Array[Float]) => A): (Array[Float], Seq[A]) =
    Lens.unfit(this, inputs.length, taps).foreach(reason => throw IllegalArgumentException(reason))
    session.overflow(inputs.length).foreach(throw _)
    val placed = Seq(Part(session, inputs, 0, Sources.none))
    val states = taps.map(_ => new Array[Float](dim))
    evaluated(placed) {
      forward(placed, tap = Some(l => Lens.readLayer(stack, x, l, config, maxBatch, taps, states, residuals)), steer = steering)
      results.project(x, Seq(inputs.length - 1))
      val own = readLogits(0, new Array[Float](vocabSize))
      matrices.foreach(_.carry(backend, states, taps, onHost = placement.isDefined || backend.expertCache.exists(_.awayBytes > 0L)))
      val row = new Array[Float](vocabSize)
      (own, Lens.groups(taps, layers - 1).flatMap { group =>
        backend.write(last, if group.length == 1 then states(group.head) else group.toArray.flatMap(states(_)), group.length * dim)
        results.projectLast(group.length)
        group.indices.map(i => read(own, taps(group(i)), readLogits(i, row)))
      }.toVector)
    }

  private def readLogits(row: Int, into: Array[Float]): Array[Float] = into.tap(backend.read(logits, row * vocabSize, _))

  /** Runs all layers over the rows of `parts` and leaves the residual stream in `x`. Operations
    * that do not depend on position treat the rows as one batch. Rotary embedding, the cache,
    * and attention work on each run separately. `tap` is called with `l` when the state after
    * layer `l` is in `x`, for all rows of it. The logit lens reads this. By default `tap`
    * does nothing.
    */
  private def forward(parts: Seq[Part], fixedRows: Int = 0, tap: Option[Int => Unit] = None, decode: Boolean = false, steer: Option[LensSteering.Prepared] = None): Unit =
    val used = parts.map(_.inputs.length).sum
    val n = if fixedRows == 0 then used else fixedRows
    require(used <= n && (fixedRows == 0 || (n <= maxBatch && memory.isEmpty && experts.isEmpty)))
    if used < n then java.util.Arrays.fill(embedHost, used * dim, n * dim, 0f)
    // The first row of each input is its embedding, or the row its source provides. Rows from
    // elsewhere arrive as the model takes them, without the scale of the model's own
    // embeddings. The device itself looks up the tokens of a prompt.
    val prompt = placement.isEmpty && fixedRows == 0 && used > MaxLogitRows && !backend.splitting && weights.embedded(parts.flatMap(_.inputs), x)
    if !prompt then for part <- parts do
      loop(part.inputs.length) { t =>
        val at = (part.row0 + t) * dim
        part.inputs(t).fold(weights.embed(_, embedHost, at))((source, row) => System.arraycopy(part.sources(source).values, row * inputWidth, embedHost, at, dim))
      }
    // The launch sequence uploads these rows first and then asks for the runs
    // (`LayerPass.apply`). The device works while the host makes those runs. The tokens are
    // made where the model's layers read them.
    lazy val tokens = parts.flatMap(_.inputs.map(_.fold(Option(_))((_, _) => None))).toIndexedSeq

    /** What rows of sources add to the state after layer `l`. This is the part of their
      * width after the first `l + 1` times the model's width.
      */
    def addition(l: Int): Option[Array[Float]] =
      Option.when(l < deepstack && parts.exists(_.inputs.exists(!_.isToken))) {
        val extra = new Array[Float](Sizes.elements(n, dim))
        for part <- parts; t <- part.inputs.indices do
          part.inputs(t).fold(_ => ()) { (source, row) =>
            System.arraycopy(part.sources(source).values, row * inputWidth + (l + 1) * dim, extra, (part.row0 + t) * dim, dim)
          }
        extra
      }
    // A row's n-gram window reaches back into what its sequence read before the pass.
    layerPass(x, if prompt then Array.emptyFloatArray else embedHost, n, parts.flatMap(_.runs), fixedRows > 0 || decode, i => if i < used then tokens(i) else None, addition, tap, decode,
      config.ngrams.fold(Array.emptyIntArray)(_.rowsOfPass(n, parts.map(p => NgramShape.Read(p.row0, p.inputs, p.session.history.earlier, p.session.history.videoSources.contains)))), steer)

object Transformer:
  private[model] def passRows(config: ModelConfig, batch: Int, longPasses: Boolean = true): Int =
    if longPasses && config.perLayerInput.isEmpty && (config.streams.isEmpty || config.experts.nonEmpty && batch <= DefaultBatch) then Batches.residualRows(batch) else batch

  /** Most rows whose logits one pass can return, and so the most sequences it can advance. */
  val MaxLogitRows = 32

  val DefaultBatch = 1024

  /** How many marks a session of a model that remembers can go back to. Each is a copy of
    * its memory.
    */
  val MaxMarks = 4
