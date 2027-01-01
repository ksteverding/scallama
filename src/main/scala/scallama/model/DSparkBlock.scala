package scallama.model

import scallama.Sizes
import scallama.{loop, Top}
import scallama.backend.{Activation, Backend, KvLayout, Rotation, Span}
import scallama.gguf.{Dequant, GgufFile}
import java.util.Arrays
import scala.annotation.tailrec

/** Inkling 2 Mini's DSpark block drafter with a recurrent Markov head.
  *
  * Each sequence has a cache with sliding rings on windowed layers (keeping `preceding`
  * context positions before the anchor plus the block) and a full cache on global layers,
  * alongside its last committed Markov context vector. A draft writes a temporary block
  * past the committed context; the next target rows replace it.
  *
  * The decoder worker owns the buffers and runs one sequence at a time. The target owns the
  * embedding table and output projection.
  */
private[scallama] final class DSparkBlock[M <: Transformer & Singleton](
    val model: M, draft: GgufFile, val config: DSparkConfig, proposals: Int, val passRows: Int, positions: Int,
):
  import model.backend
  import config.{blockSize, dim, eps, headDim, heads, hidden, kvHeads, preceding, rank, softCap, vocab}
  import DSparkBlock.{Trace, Workspace}

  require(proposals > 0 && proposals < blockSize && proposals < CheckStates.Rows,
    s"DSpark proposals of $proposals must be in 1 until ${blockSize.min(CheckStates.Rows)}")
  require(positions >= blockSize && positions <= config.context,
    s"DSpark cache positions of $positions must fit block_size $blockSize within ${config.context}")
  require(backend.capsScoresAt(None), "DSpark needs uncapped attention")

  private val weights  = DSparkWeights.load(backend, draft, config)
  private val work     = Workspace[backend.Buf](config, proposals, positions)(backend.alloc)
  private val tapped   = Vector.fill(config.taps.size)(backend.allocRows(passRows, dim))
  private val masks    = decodeMasks()
  private val anchor   = new Array[Int](1)
  private val rnnState = new Array[Float](rank)
  private val pairBuf  = new Array[Float](Sizes.elements(2, rank))
  private val jointRaw = new Array[Float](Sizes.elements(2, rank))
  private val scale    = (1.0 / Math.sqrt(headDim)).toFloat
  private val shape    = AttentionShape(headDim, kvHeads, config.window, config.theta, ropeFactors = false)
  private val rotation = Rotation(shape.frequencies(None, None), Architecture.Dflash.ropePairing)
  backend.prepareRotation(rotation.frequencies)

  // Visits entering a loop pass after the first share the prelude state that entered `coreStart`.
  private val sourceVisit: Vector[Int] =
    val loopShape = model.config.looping
    config.taps.map { visit =>
      if visit == model.config.layers then -1
      else loopShape.fold(visit) { s =>
        val span = s.coreEnd - s.coreStart
        if visit > s.coreStart && visit < s.coreStart + s.nPasses * span && (visit - s.coreStart) % span == 0 then s.coreStart
        else visit
      }
    }

  // Captured rows, including any plain steps waiting for the same projection.
  private var passed = 0

  val limit: Int = positions.min(config.context)
  val layout: KvLayout = DSparkBlock.layout(config, limit)

  final case class Cache(kv: backend.KvCache, fRnn: backend.Buf, layout: KvLayout)
  def newCache(initial: Int = limit): Cache =
    val shape = DSparkBlock.layout(config, initial.min(limit))
    Cache(backend.kvCache(shape), backend.alloc(dim), shape)

  private def decodeMasks(): backend.Buf =
    val rows = blockSize - 1
    val flat = new Array[Float](Sizes.elements(rows, dim))
    loop(rows)(r => Dequant.row(weights.maskEmbd, r, flat, r * dim))
    val buf = backend.alloc(flat.length)
    backend.write(buf, flat, flat.length)
    buf

  /** Captures the `rows` rows of `LayerPass.x` entering target visit `visit`. */
  def takeBefore(visit: Int, rows: Int, offset: Int = 0): Unit =
    for k <- sourceVisit.indices if sourceVisit(k) == visit do
      require(rows <= passRows - offset, s"a pass of $rows rows after $offset, with room for $passRows")
      passed = offset + rows
      backend.copy(model.layerPass.x, 0, tapped(k), offset * dim, rows * dim)

  /** Captures the output-normalized target states after the final visit. */
  def takeAfter(visit: Int, rows: Int, offset: Int = 0): Unit =
    if visit == model.config.layers - 1 then
      require(rows <= passRows - offset, s"a pass of $rows rows after $offset, with room for $passRows")
      passed = offset + rows
      val outNorm = model.stack.weights.outNorm.getOrElse(throw IllegalStateException("Inkling 2 target has no output_norm.weight"))
      def normalize(to: backend.Buf): Unit = backend.rmsNorm(model.layerPass.x, outNorm, rows, dim, model.config.normEps, to)
      if offset == 0 then normalize(tapped.last)
      else
        require(rows == 1, "only plain steps accumulate in the tap buffers")
        backend.within(tapped.last, offset * dim, dim) match
          case Some(to) => normalize(to)
          case None =>
            normalize(work.h)
            backend.copy(work.h, 0, tapped.last, offset * dim, dim)

  /** Appends `rows` committed target rows, from pass row `first`, to `cache` from `position` on,
    * and updates the cache's Markov context vector from the last appended row.
    */
  def append(cache: Cache, position: Int, first: Int, rows: Int): Unit =
    require(rows > 0 && first >= 0 && first + rows <= passed, s"rows $first until ${first + rows} of a pass of $passed")
    cache.layout.checkRange(position, rows)
    for done <- 0 until rows by work.appended do
      val n    = (rows - done).min(work.appended)
      val span = Span(0, n, position + done)
      for (layer, i) <- weights.layers.zipWithIndex do
        mixTaps(layer.ctxMix, first + done, n, work.x)
        backend.rmsNorm(work.x, layer.ctxNorm, n, dim, eps, work.x)
        backend.matmul(work.x, n)(layer.kCtx -> work.key, layer.vCtx -> work.value)
        backend.storeKeysValues(cache.kv, i, span, work.key, work.value, kvHeads, headDim, Some(layer.kCtxNorm), None, eps, rotation)
    mixTaps(weights.markov.ctxMix, first + rows - 1, 1, cache.fRnn)
    backend.rmsNorm(cache.fRnn, weights.markov.ctxNorm, 1, dim, eps, cache.fRnn)

  /** Runs a block of `length + 1` rows (anchor plus `length` masks) and then proposes up to
    * `length` tokens sequentially with the recurrent Markov head. Because every query sees the
    * whole block, a shorter block computes different proposals than truncating a longer one.
    */
  def propose(cache: Cache, position: Int, pending: Int, length: Int, k: Option[Int], trace: Option[Trace] = None)(
      choose: (Array[Float] | Top) => Option[Int]): Unit =
    require(length > 0 && length <= proposals, s"DSpark draft length $length outside 1..$proposals")
    require(pending >= 0 && pending < vocab, s"pending token $pending outside vocabulary $vocab")
    val rows = length + 1
    cache.layout.checkRange(position, rows)
    k.foreach(few => backend.claimTop(vocab, few.min(vocab)))

    anchor(0) = pending
    backend.lookUp(model.stack.weights.embedding, anchor, 1, work.x)
    backend.rmsNorm(work.x, weights.tokenEmbdNorm, 1, dim, eps, work.x)
    backend.copy(masks, 0, work.x, dim, length * dim)

    for (layer, i) <- weights.layers.zipWithIndex do
      attention(i, layer, cache.kv, position, rows)
      feedForward(layer, rows)
      trace.foreach(_.layer(i, backend.readArray(work.x, 0, rows * dim)))

    backend.copy(work.x, dim, work.h, 0, length * dim)
    backend.rmsNorm(work.h, weights.outputNorm, length, dim, eps, work.h)
    backend.matmul(work.h, length)(model.stack.weights.output -> work.logits)
    select(cache.fRnn, pending, length, k, trace)(choose)

  private def mixTaps(mix: IArray[Float], first: Int, n: Int, dst: backend.Buf): Unit =
    val elems = n * dim
    backend.copy(tapped(0), first * dim, dst, 0, elems)
    backend.scale(dst, mix(0), elems)
    for t <- 1 until mix.length do
      backend.copy(tapped(t), first * dim, work.mixTmp, 0, elems)
      backend.scale(work.mixTmp, mix(t), elems)
      backend.add(dst, work.mixTmp, elems)

  private def attention(index: Int, layer: DSparkWeights.Layer[backend.Weight], kv: backend.KvCache, position: Int, rows: Int): Unit =
    backend.rmsNorm(work.x, layer.attnNorm, rows, dim, eps, work.h)
    backend.matmul(work.h, rows)(layer.query -> work.query, layer.key -> work.key, layer.value -> work.value)
    val span = Span(0, rows, position, causal = false)
    backend.prepareQueries(work.query, span, heads, headDim, Some(layer.qNorm), eps, rotation)
    backend.storeKeysValues(kv, index, span, work.key, work.value, kvHeads, headDim, Some(layer.kNorm), None, eps, rotation)
    // Rotate at the original positions. Only the view of the keys starts at the common left edge.
    val first = if config.windowed(index) then (position - preceding).max(0) else 0
    backend.attention(work.query, kv, index, span.copy(keyStart = first), heads, kvHeads, headDim, scale, Int.MaxValue, work.attended)
    backend.matmulAdding(work.attended, rows)(layer.output, dim, work.x, work.h)

  private def feedForward(layer: DSparkWeights.Layer[backend.Weight], rows: Int): Unit =
    backend.rmsNorm(work.x, layer.ffnNorm, rows, dim, eps, work.h)
    backend.matmul(work.h, rows)(layer.gate -> work.gate, layer.up -> work.up)
    backend.gatedMatmulAdding(work.gate, work.up, rows, hidden, Activation.Silu)(layer.down, dim, work.x, work.h)

  private def select(fRnn: backend.Buf, pending: Int, length: Int, k: Option[Int], trace: Option[Trace])(
      choose: (Array[Float] | Top) => Option[Int]): Unit =
    Arrays.fill(rnnState, 0f)
    backend.copy(fRnn, 0, work.jointIn, 2 * rank + dim, dim)

    @tailrec def step(i: Int, previous: Int): Unit =
      if i < length && previous >= 0 && previous < vocab then
        System.arraycopy(rnnState, 0, pairBuf, 0, rank)
        Dequant.row(weights.markov.w1, previous, pairBuf, rank)
        backend.write(work.jointIn, pairBuf, 2 * rank)
        backend.copy(work.h, i * dim, work.jointIn, 2 * rank, dim)
        backend.matmul(work.jointIn, 1)(weights.markov.jointProj -> work.jointOut)
        backend.addBias(work.jointOut, weights.markov.jointBias, 1, 3 * rank)
        // The third part is independent of the new state. tanh(x) is a soft cap of one.
        val correction = backend.within(work.jointOut, 2 * rank, rank).getOrElse {
          backend.copy(work.jointOut, 2 * rank, work.correction, 0, rank)
          work.correction
        }
        backend.softCap(correction, 1f, rank)
        backend.matmul(correction, 1)(weights.markov.w2 -> work.stepLogits)
        backend.addBias(work.stepLogits, weights.markov.w2Bias, 1, vocab)
        val baseRow = backend.within(work.logits, i * vocab, vocab).getOrElse {
          backend.copy(work.logits, i * vocab, work.baseRow, 0, vocab)
          work.baseRow
        }
        backend.add(work.stepLogits, baseRow, vocab)
        backend.softCap(work.stepLogits, softCap, vocab)
        trace.foreach(_.logits(i, backend.readArray(work.stepLogits, 0, vocab)))
        val scores: Array[Float] | Top = k match
          case Some(few) => backend.top(work.stepLogits, 1, vocab, few.min(vocab)).head
          case None      => backend.readArray(work.stepLogits, 0, vocab)
        val next = choose(scores)
        if trace.nonEmpty || i + 1 < length && next.nonEmpty then
          backend.read(work.jointOut, 0, jointRaw)
          loop(rank) { j =>
            val gate = 1.0 / (1.0 + Math.exp(-jointRaw(j).toDouble))
            val cand = Math.tanh(jointRaw(rank + j).toDouble)
            rnnState(j) = (gate * rnnState(j) + (1.0 - gate) * cand).toFloat
          }
          trace.foreach(_.state(i, rnnState.clone()))
        next match
          case Some(token) => step(i + 1, token)
          case None        => ()

    step(0, pending)

private[scallama] object DSparkBlock:
  private val TargetRows = 256

  /** A numerical check can inspect block states after each layer, recurrent states and logits. */
  trait Trace:
    def layer(index: Int, states: Array[Float]): Unit
    def state(step: Int, values: Array[Float]): Unit
    def logits(step: Int, values: Array[Float]): Unit

  def layout(c: DSparkConfig, positions: Int): KvLayout =
    val limit   = positions.min(c.context)
    val windows = c.windowed.map(local => if local then c.window else Int.MaxValue)
    KvLayout.windowed(limit, Vector.fill(c.layers)(c.kvDim), windows)(_ => c.blockSize)

  /** Estimated device bytes for weights, one cache, tapped target rows and scratch. */
  def bytes(backend: Backend, file: GgufFile, config: DSparkConfig, positions: Int, passRows: Int): Long =
    val weights  = DSparkWeights.validate(file, config).uploaded
    val cache    = backend.kvCacheBytes(layout(config, positions))
    val tapped   = config.taps.size.toLong * backend.allocationBytes(passRows.toLong * config.dim * 4L)
    val appended = layout(config, positions).layers.map(_.capacity).min.min(TargetRows)
    val rows     = config.blockSize
    val masks    = config.blockSize - 1
    val workElems =
      2L * rows.max(appended) * config.dim + rows.toLong * (config.dim + 2L * config.qDim + 2L * config.hidden) +
        2L * rows.max(appended) * config.kvDim + (masks.toLong + 2L) * config.vocab +
        config.jointIn + config.jointOut + config.rank + (masks.toLong + 1L) * config.dim
    weights + cache + tapped + backend.allocationBytes(workElems * 4L)

  private final class Workspace[Buf](c: DSparkConfig, proposals: Int, positions: Int)(allocate: Int => Buf):
    private val rows = c.blockSize
    val appended: Int = layout(c, positions).layers.map(_.capacity).min.min(TargetRows)
    private def batch(width: Int)  = allocate(Math.multiplyExact(rows, width))
    private def either(width: Int) = allocate(Math.multiplyExact(rows.max(appended), width))
    val x          = either(c.dim)
    val mixTmp     = either(c.dim)
    val h          = batch(c.dim)
    val query      = batch(c.qDim)
    val key        = either(c.kvDim)
    val value      = either(c.kvDim)
    val attended   = batch(c.qDim)
    val gate       = batch(c.hidden)
    val up         = batch(c.hidden)
    val logits     = allocate(Math.multiplyExact(proposals, c.vocab))
    val stepLogits = allocate(c.vocab)
    val baseRow    = allocate(c.vocab)
    val jointIn    = allocate(c.jointIn)
    val jointOut   = allocate(c.jointOut)
    val correction = allocate(c.rank)
