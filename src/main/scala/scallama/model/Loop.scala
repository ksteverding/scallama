package scallama.model

import scallama.Sizes
import scallama.backend.{Backend, LoopControl, LoopHeard, OwnTaps, Span, Within}
import scallama.backend.LoopFusion.RunSteps
import scallama.model.inkling2.Inkling2Config

/** A pass through a looped model (Inkling 2). The engine treats every call of a layer as a
  * layer of its own, in the order the calls run: the layers before the loop, the loop's
  * layers once for each loop pass, then the layers after it. A call has its own keys, values
  * and convolution state for a sequence, and the weights of the layer it runs.
  *
  * In addition to the residual stream, each row keeps state for the current pass: the inputs
  * of the layers that begin a block, which every later layer mixes into what it reads; the
  * state the loop began with, which each loop pass starts from again; and from the loop pass
  * before, the blocks it saved except the first one and the state it ended with, which the
  * layers of the next pass listen to. The rows of a whole pass keep this here, so that
  * `LayerPass`, the pass around the layers, sees rows of the model's width before the first
  * call and after the last.
  */
private[model] final class Loop[B <: Backend & Singleton](val weights: LoopWeights[B], config: ModelConfig, maxBatch: Int, maxPass: Int):
  val backend: weights.backend.type = weights.backend
  import backend.Buf
  import config.{dim, normEps}
  import weights.{kvDim, qDim, shape}
  import shape.{attnResBlockSize as blockSize, coreEnd, coreStart, headDim, nConv, nHead, nHeadKv, nLayer, nPasses, nRelative}

  private val ops  = backend.loopOps.getOrElse(throw IllegalStateException(s"${backend.name} has no operations for a looped model"))
  private val span = coreEnd - coreStart
  /** How many blocks a row has saved before `layer`, and how many over all layers. */
  private def savedBefore(layer: Int): Int = Loop.savedBefore(shape, layer)
  private val saved = savedBefore(nLayer)
  require(saved <= ops.mostBlocks, s"the model mixes $saved saved blocks, and ${backend.name} reads at most ${ops.mostBlocks}. Use --backend cpu.")
  private val heard = Loop.heard(shape)
  // A row's state, one vector at a time: the saved blocks, the state the loop began with,
  // and from the pass before, the blocks that are listened to and the state it ended with.
  private val (restart, heardFirst, heardEnd) = (saved, saved + 1, saved + 1 + heard.size)
  private val width = Math.toIntExact(Loop.stateRow(shape, dim))

  private val state: Buf = backend.alloc(Math.multiplyExact(maxPass, width))

  // Scratch of a batch. A layer reads up to three inputs, and four messages of the pass before.
  private def scratch(of: Int): Buf = backend.alloc(Math.multiplyExact(maxBatch, of))
  private val inputs   = IndexedSeq.fill(3)(scratch(dim))
  private val messages = IndexedSeq.fill(4)(scratch(dim))
  private val (q, gate, attended)        = (scratch(qDim), scratch(qDim), scratch(qDim))
  private val (relative, sinks)          = (scratch(Sizes.elements(nHead, nRelative)), scratch(nHead))
  private val (k, v, keys, values)       = (scratch(kvDim), scratch(kvDim), scratch(kvDim), scratch(kvDim))
  private val (keyTaps, valueTaps)       = (scratch(Sizes.elements(nHeadKv, nConv)), scratch(Sizes.elements(nHeadKv, nConv)))
  private val (projected, out, fed)      = (scratch(dim), scratch(dim), scratch(dim))
  // Projection groups precomputed for each physical layer: all on one input for windowed calls that do not
  // listen, or split across the three inputs (q/rel/sinks/gate, k/+taps, v/+taps) for full and listening calls.
  private val groupedProducts: IArray[IndexedSeq[Seq[(backend.Weight, Buf)]]] = weights.layers.map { w =>
    IndexedSeq(
      Seq(w.q -> q, w.relative -> relative, w.sinks -> sinks, w.gate -> gate),
      Seq(w.k -> k) ++ w.keyTaps.map(_ -> keyTaps),
      Seq(w.v -> v) ++ w.valueTaps.map(_ -> valueTaps),
    )
  }
  private val joinedProducts: IArray[IndexedSeq[Seq[(backend.Weight, Buf)]]] = groupedProducts.map(g => IndexedSeq(g.flatten))
  private val threeMessages: IndexedSeq[Buf] = messages.take(3)

  /** Starts a pass from the `n` embedded rows of `x`. This model family normalizes its embeddings. */
  def begin(x: Buf, n: Int): Unit =
    require(n <= maxPass, s"a pass of $n rows, where the loop holds $maxPass")
    backend.rmsNorm(x, weights.embeddingGain, n, dim, normEps, x)

  /** Runs the `l`-th call for the first `n` rows of `x`. Where a pass has several batches,
    * these are the rows from `first` on. The caches and memories are those of the rows'
    * sequences. After the last call, `x` holds what the output reads.
    */
  def runLayer(l: Int, x: Buf, n: Int, first: Option[Int], caches: Seq[(backend.KvCache, Span)], memories: Seq[(backend.Memory, Span)]): Unit =
    step(l, x, n, first, caches, memories)((), ())

  /** The single-token pass for developers reads the last experts' residual before the output mixes it. */
  def observe(l: Int, x: Buf, cache: backend.KvCache, memory: backend.Memory, span: Span)(attention: => Unit, experts: => Unit): Unit =
    step(l, x, 1, None, Seq(cache -> span), Seq(memory -> span))(attention, experts)

  private inline def step(l: Int, x: Buf, n: Int, first: Option[Int], caches: Seq[(backend.KvCache, Span)], memories: Seq[(backend.Memory, Span)])(
      inline afterAttention: Unit, inline afterExperts: Unit): Unit =
    require(n <= maxBatch, s"a batch of $n rows, where the loop has scratch for $maxBatch")
    val looping = l >= coreStart && l < coreStart + nPasses * span
    val layer   = shape.layerOf(l)
    val w       = weights.layers(layer)
    val row0    = Math.multiplyExact(first.getOrElse(0), width)
    def kept(vector: Int): Within[Buf] = Within(state, width, Math.addExact(row0, vector * dim))
    val now     = Within(x, dim, 0)
    // The loop begins. Its first pass saves the state it begins with. A later pass saves what
    // the pass before leaves, and begins from the state the loop began with.
    if looping && layer == coreStart then
      if l == coreStart then ops.move(now, kept(restart), n, dim)
      else if heard.size == 1 then ops.moveThree(kept(heard.head), kept(heardFirst), now, kept(heardEnd), kept(restart), now, n, dim)
      else
        for (block, i) <- heard.zipWithIndex do ops.move(kept(block), kept(heardFirst + i), n, dim)
        ops.move(now, kept(heardEnd), n, dim)
        ops.move(kept(restart), now, n, dim)
    // A layer in a pass after the first listens to the pass before.
    val told = w.listening.filter(_ => l >= coreStart + span)
    val groups = if w.windowed && told.isEmpty then joinedProducts(layer) else groupedProducts(layer)
    val listened = told.map(t => LoopHeard(kept(heardFirst), heard.size, kept(heardEnd), t.queries, t.gates, messages))
    if ops.enterProject(kept(0), savedBefore(layer), now, n, dim, normEps, w.inputQueries, w.inputGains, inputs, listened, groups) eq RunSteps then
      for t <- told do ops.mix(kept(heardFirst), heard.size, kept(heardEnd), n, dim, t.queries, messages)
      val read = entered(w, x, n, kept(0), savedBefore(layer), told)
      for j <- groups.indices do backend.matmul(read(j), n)(groups(j)*)
    val prepared = ops.prepareQkv(q, relative, k, v, n, w.qkv, w.keyTaps.map(_ => OwnTaps(keyTaps, headDim)),
      w.valueTaps.map(_ => OwnTaps(valueTaps, headDim)), l, caches, memories)
    if prepared eq RunSteps then
      ops.clip(q, n, nHead, headDim, Some(w.qClip), shape.qkClip)
      ops.clip(relative, n, nHead, nRelative, Some(w.relativeClip), shape.relativeClip)
      ops.convolve(k, memories, l, 0, kvDim, w.kConv, nConv, w.keyTaps.map(_ => OwnTaps(keyTaps, headDim)), keys)
      ops.clip(keys, n, nHeadKv, headDim, None, shape.qkClip)
      ops.convolve(v, memories, l, kvDim, kvDim, w.vConv, nConv, w.valueTaps.map(_ => OwnTaps(valueTaps, headDim)), values)
      backend.rmsNorm(values, weights.unitHead, n * nHeadKv, headDim, normEps, values)
      for (cache, stretch) <- caches do backend.kvStore(cache, l, stretch, keys, values)
    ops.attend(q, relative, sinks, caches, l, w.heads, w.bias, attended)
    if ops.gateMatmul(attended, gate, n, qDim, w.out, projected) eq RunSteps then
      backend.gateBy(attended, gate, n * qDim, 1)
      backend.matmul(attended, n)(w.out -> projected)

    // A layer that begins a block saves what it read, and continues with what its attention put out alone.
    val savedBlock = Option.when(layer % blockSize == 0)(kept(savedBefore(layer)))
    if ops.convolveResidual(projected, memories, l, 2 * kvDim, dim, w.afterAttention, nConv, x, savedBlock) eq RunSteps then
      ops.convolve(projected, memories, l, 2 * kvDim, dim, w.afterAttention, nConv, None, out)
      savedBlock match
        case Some(dst) =>
          ops.move(now, dst, n, dim)
          backend.copy(out, 0, x, 0, n * dim)
        case None => backend.add(x, out, n * dim)

    afterAttention
    val ffnControl = told.map(t => LoopControl(messages(3), t.gates(3)))
    if ops.feedForward(kept(0), savedBefore(layer + 1), now, n, dim, normEps, w.ffnQuery, w.ffnGain, fed, ffnControl,
        w.router, w.experts, w.used, shape.activation, config.expertRouting, projected) eq RunSteps then
      ops.mix(kept(0), savedBefore(layer + 1), now, n, dim, w.ffnQuery, Seq(fed))
      for t <- told do ops.control(fed, messages(3), n, dim, t.gates(3), fed)
      backend.rmsNorm(fed, w.ffnGain, n, dim, normEps, fed)
      backend.expertFfn(fed, n, w.router, w.experts, w.used, shape.activation, config.expertRouting, projected)
    if ops.convolveResidual(projected, memories, l, 2 * kvDim + dim, dim, w.afterExperts, nConv, x, None) eq RunSteps then
      ops.convolve(projected, memories, l, 2 * kvDim + dim, dim, w.afterExperts, nConv, None, out)
      backend.add(x, out, n * dim)

    afterExperts
    // After the last layer, the output mixes the blocks and the last state in place into x.
    if l == config.layers - 1 then ops.mix(kept(0), saved, now, n, dim, weights.outputQuery, Seq(x))

  /** What the queries, keys and values of a layer call are made of: one buffer for all three,
    * or one for each. A layer after the first mixes them from the `count` saved `blocks` and
    * `x`. A call that listens (`told`) gates each of them with what the pass before tells it.
    * Then each is normalized, by the layer's one gain or by the gain of what reads it.
    */
  private def entered(w: weights.Layer, x: Buf, n: Int, blocks: Within[Buf], count: Int, told: Option[weights.Listening]): IndexedSeq[Buf] =
    val gains = w.inputGains
    w.inputQueries match
      case None =>
        // The first layer reads what comes in as it is.
        val read = inputs.take(gains.length)
        for (gain, to) <- gains.zip(read) do backend.rmsNorm(x, gain, n, dim, normEps, to)
        read
      case Some(queries) =>
        val mixed = inputs.take(if w.windowed then 1 else 3)
        ops.mix(blocks, count, Within(x, dim, 0), n, dim, queries, mixed)
        // Where gates run one by one, the first input is written last: a windowed layer gates all three from it.
        for t <- told do ops.controls(IndexedSeq.tabulate(3)(j => mixed(j % mixed.length)), threeMessages, n, dim, t.gates.take(3), inputs)
        val read = if told.isDefined then inputs else mixed
        for (to, j) <- read.zipWithIndex do backend.rmsNorm(to, gains(j % gains.length), n, dim, normEps, to)
        read

private[model] object Loop:
  private def savedBefore(shape: Inkling2Config, layer: Int): Int = (layer + shape.attnResBlockSize - 1) / shape.attnResBlockSize

  /** The saved blocks of a loop pass that the next pass listens to: all but the first. */
  private def heard(shape: Inkling2Config): Range = savedBefore(shape, shape.coreStart) + 1 until savedBefore(shape, shape.coreEnd)

  /** Values a row of a pass keeps of its state in a model of width `dim`: its saved blocks,
    * the state the loop began with, and from the pass before, what is listened to and the
    * state it ended with.
    */
  def stateRow(shape: Inkling2Config, dim: Int): Long = (savedBefore(shape, shape.nLayer) + heard(shape).size + 2L) * dim

  /** Values a row of a batch takes from a loop's scratch: seven rows of inputs and messages
    * and three more rows of the model's width; queries with their gates and what they attend;
    * the scores of relative places and of the sinks; keys and values before and after their
    * convolution; and the taps of both.
    */
  def scratchRow(shape: Inkling2Config, dim: Int): Long =
    import shape.{headDim, nConv, nHead, nHeadKv, nRelative}
    10L * dim + 3L * nHead * headDim + nHead * (nRelative + 1L) + 4L * nHeadKv * headDim + 2L * nHeadKv * nConv
