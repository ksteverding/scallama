package scallama.model

import scallama.Sizes
import scallama.Top
import scallama.backend.{Activation, KvLayout, Rotation, Span}
import scallama.gguf.GgufFile

/** Muse Glimmer's DFlash2. Each sequence has its own ring of target keys and values.
  * A draft writes a temporary block just past them. The next target rows replace it,
  * including the rows of proposals the target accepted.
  *
  * The decoder worker owns the buffers and uses them for one batch at a time.
  * The target owns the embedding table and the final vocabulary projection.
  *
  * @param blocks    how many sequences can draft together
  * @param proposals the most tokens proposed for one of them
  * @param passRows  the most rows of a target's pass
  */
private[scallama] final class DFlashBlock[M <: Transformer & Singleton](
    val model: M, draft: GgufFile, config: DFlashConfig, blocks: Int, proposals: Int, passRows: Int,
):
  import model.backend
  import config.{blockSize, dim, eps, headDim, heads, kvHeads, window}
  import DFlashBlock.{Trace, Workspace}

  require(blocks > 0 && proposals > 0 && proposals < blockSize)
  require(backend.capsScoresAt(None), "DFlash2 needs uncapped attention")
  private val weights = DFlashWeights.load(backend, draft, config)
  private val selector = DFlashSelector(weights.selector, config)
  private val convolution = DFlashConvolution[backend.type](backend, config, blocks)
  private val work = Workspace[backend.Buf](config, blocks, proposals)(backend.alloc)
  private val target = TappedRows[backend.type](backend, dim, passRows, DFlashBlock.TargetRows)
  private val tokens = Array.fill(Sizes.elements(blocks, blockSize))(config.mask)
  private val scale = (1.0 / Math.sqrt(headDim)).toFloat
  private val shape = AttentionShape(headDim, kvHeads, window, config.theta, ropeFactors = false)
  private val rotation = Rotation(shape.frequencies(None, None), Architecture.Dflash.ropePairing)
  backend.prepareRotation(rotation.frequencies)

  val layout: KvLayout = DFlashBlock.layout(config)
  type Cache = model.backend.KvCache
  def newCache(): Cache = backend.kvCache(layout)

  /** Reads the `rows` rows of the target's pass as its layer `layer` has just left them. */
  def take(layer: Int, rows: Int): Unit =
    val tap = config.taps.indexOf(layer)
    if tap >= 0 then target.add(weights.fc(tap), begins = tap == 0, model.layerPass.x, rows)

  /** Appends `rows` rows of the target's last pass, from its row `first` on, as the rows of `cache`
    * from `position` on. Each draft layer reads the same projected context. Its input convolution
    * only applies to the mask block.
    */
  def append(cache: Cache, position: Int, first: Int, rows: Int): Unit =
    layout.checkRange(position, rows)
    for done <- 0 until rows by work.appended do
      val n    = (rows - done).min(work.appended)
      val span = Span(0, n, position + done)
      target.copy(first + done, n, work.x)
      backend.rmsNorm(work.x, weights.encoderNorm, n, dim, eps, work.x)
      for (layer, i) <- weights.layers.zipWithIndex do
        backend.matmul(work.x, n)(layer.key -> work.key, layer.value -> work.value)
        backend.storeKeysValues(cache, i, span, work.key, work.value, kvHeads, headDim, Some(layer.kNorm), None, eps, rotation)

  final case class Lane(cache: Cache, position: Int, pending: Int)

  /** All queries attend to the entire trained block, even when only a few proposals will
    * be checked. Only the mask rows requested by the caller need vocabulary scores.
    */
  def propose(lanes: IndexedSeq[Lane], length: Int, trace: Option[Trace] = None)(choose: (Int, Top) => Option[Int]): Unit =
    require(lanes.nonEmpty && lanes.size <= blocks && length > 0 && length <= proposals)
    val rows = lanes.size * blockSize
    val scored = lanes.size * length
    require(scored <= work.masks)
    val sequences = lanes.indices.map { i =>
      val lane = lanes(i)
      layout.checkRange(lane.position, blockSize)
      require(lane.pending >= 0 && lane.pending < config.vocab)
      tokens(i * blockSize) = lane.pending
      backend.Sequence(lane.cache, Span(i * blockSize, blockSize, lane.position, causal = false), None)
    }
    backend.claimTop(config.vocab, config.topK)
    backend.lookUp(model.stack.weights.embedding, tokens, rows, work.x)
    for (layer, i) <- weights.layers.zipWithIndex do
      attention(i, layer, rows, sequences)
      feedForward(layer, rows)
      trace.foreach(_.layer(i, backend.readArray(work.x, 0, rows * dim)))
    for i <- lanes.indices do backend.copy(work.x, (i * blockSize + 1) * dim, work.h, i * length * dim, length * dim)
    backend.rmsNorm(work.h, weights.outputNorm, scored, dim, eps, work.h)
    backend.matmul(work.h, scored)(model.stack.weights.output -> work.logits, weights.selector.hidden -> work.projected)
    trace.foreach(_.logits(backend.readArray(work.logits, 0, scored * config.vocab)))
    val candidates = backend.top(work.logits, scored, config.vocab, config.topK)
    val projected = backend.readArray(work.projected, 0, scored * config.rank)
    for i <- lanes.indices do
      val first = i * length
      selector.select(lanes(i).pending, candidates.slice(first, first + length), projected, first)(choose(i, _))

  private def attention(index: Int, layer: DFlashWeights.Layer[backend.Weight], rows: Int, sequences: Seq[backend.Sequence]): Unit =
    backend.rmsNorm(work.x, layer.attnNorm, rows, dim, eps, work.h)
    val input = convolution.prepare(layer.attnConv, work.h, rows)
    backend.matmul(input, rows)(layer.query -> work.query, layer.key -> work.key, layer.value -> work.value)
    backend.attend(work.query, work.key, work.value, work.attended, index, sequences, heads, kvHeads, headDim,
      rotation.frequencies, rotation.pairing, Some(layer.qNorm), Some(layer.kNorm), None, eps, scale, window)
    backend.matmul(work.attended, rows)(layer.output -> work.h)
    backend.add(work.x, convolution.finish(work.h, rows), rows * dim)

  private def feedForward(layer: DFlashWeights.Layer[backend.Weight], rows: Int): Unit =
    backend.rmsNorm(work.x, layer.ffnNorm, rows, dim, eps, work.h)
    val input = convolution.prepare(layer.ffnConv, work.h, rows)
    backend.matmul(input, rows)(layer.gate -> work.gate, layer.up -> work.up)
    backend.gatedMatmul(work.gate, work.up, rows, config.hidden, Activation.Silu)(layer.down -> work.h)
    backend.add(work.x, convolution.finish(work.h, rows), rows * dim)

private[scallama] object DFlashBlock:
  /** Target rows that are projected and appended at a time. */
  private val TargetRows = 256

  /** A numerical check can inspect the residual after each block and the unadjusted logits. */
  trait Trace:
    def layer(index: Int, states: Array[Float]): Unit
    def logits(values: Array[Float]): Unit

  def layout(c: DFlashConfig): KvLayout =
    KvLayout.windowed(c.context, Vector.fill(c.layers)(c.kvDim), Vector.fill(c.layers)(c.window))(_ => c.blockSize)

  private final class Workspace[Buf](c: DFlashConfig, blocks: Int, proposals: Int)(allocate: Int => Buf):
    private val rows = Math.multiplyExact(c.blockSize, blocks)
    val masks = Math.multiplyExact(blocks, proposals).min(Transformer.MaxLogitRows)
    /** Target rows that one step can append. The ring must have room for all of them. */
    val appended = layout(c).layers.map(_.capacity).min.min(TargetRows)
    private def batch(width: Int) = allocate(Math.multiplyExact(rows, width))
    private def either(width: Int) = allocate(Math.multiplyExact(rows.max(appended), width))
    val x = either(c.dim)
    val h = batch(c.dim)
    val query = batch(c.qDim)
    val key = either(c.kvDim)
    val value = either(c.kvDim)
    val attended = batch(c.qDim)
    val gate = batch(c.hidden)
    val up = batch(c.hidden)
    val logits = allocate(Math.multiplyExact(masks, c.vocab))
    val projected = allocate(Math.multiplyExact(masks, c.rank))
