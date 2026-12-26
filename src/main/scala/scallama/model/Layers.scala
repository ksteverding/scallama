package scallama.model

import scallama.{chained, loop, runs}
import scallama.backend.{Activation, AxisPositions, Backend, CpuAttention, Heads, HeldRows, KvCacheType, KvLayout, KvOut, Rotation, Span}
import scallama.gguf.Dequant

/** What a layer computes, for the rows of a pass: the scratch activations of a batch and the
  * kinds of layer a model can be made of. [[Transformer]] decides what a pass is and which
  * rows belong to which sequence; this takes it from there.
  */
private[model] final class Layers[B <: Backend & Singleton](val weights: Weights[B], config: ModelConfig, maxBatch: Int, maxPass: Int):
  def this(weights: Weights[B], config: ModelConfig, maxBatch: Int) = this(weights, config, maxBatch, maxBatch)

  /** The backend the weights are on. */
  val backend: weights.backend.type = weights.backend
  import backend.Buf
  import config.*
  import weights.{blocks, unitGain}

  /** A stretch of rows of one sequence: the sequence's cache, what its layers that are not
    * attention remember of it, the rows, their positions on several axes where a model has
    * them, and where the sequence has pages out of its pool, what its queries score them by
    * and how its pages are chosen inside a pass (`model.SessionCache.choosing`).
    */
  final case class Run(cache: backend.KvCache, memory: Option[backend.Memory], span: Span, places: Option[AxisPositions],
      pages: Option[PoolPages[backend.KvCache, Buf]] = None, tails: Option[ConvTails] = None, index: Option[backend.Memory] = None,
      firsts: Option[Array[Int]] = None)

  /** @param first where the batch begins in a pass of several */
  final class Batch(val runs: Seq[Run], val fixed: Boolean, val first: Option[Int] = None):
    lazy val attention =
      val groups = if fixed then runs.map(Seq(_)) else Seq(runs)
      groups.map(group => backend.attentionBatch(group.map(run => backend.Sequence(run.cache, run.span, run.places))))

  // Scratch activations, sized for the largest batch and reused by every pass. The gate and up
  // scratch also holds the shared expert's products in a routed layer.
  private val dense     = blocks.exists(_.ffn match
    case _: weights.Dense | _: weights.Beside | weights.Routed(_, _, Some(_)) => true
    case _ => false)
  private val beside    = blocks.exists(_.ffn match
    case _: weights.Beside => true
    case _ => false)
  private val shared = blocks.map(_.ffn).collect { case weights.Routed(_, _, Some(expert)) => expert }
  private val gated     = blocks.map(_.mixer).collectFirst { case a: weights.Attention if a.gated => a }.isDefined
  private val gateRows  = blocks.map(_.mixer).collect { case a: weights.Attention if a.headGate.isDefined => a.gateRows }.maxOption.getOrElse(0)

  // Inactive branches share one placeholder. No layer reads or writes it.
  private lazy val unused: Buf = backend.alloc(1)
  private def optional(elems: Int): Buf = if elems > 0 then backend.alloc(elems) else unused

  /** Scratch of `rows` rows of `width` values, refused before a product wraps. */
  private def sized(rows: Int, width: Int, what: String): Int =
    try Math.multiplyExact(rows, width)
    catch case _: ArithmeticException => throw IllegalArgumentException(s"$what sizes more values than a buffer can hold")

  /** What a sub-block puts out before it is added to the residual stream. */
  val h: Buf            = backend.alloc(sized(maxBatch, dim, "the layer's states"))
  private val qBuf: Buf = backend.alloc(sized(maxBatch, qDim, "the queries"))
  /** Queries made ready apart, before attention makes them ready in `qBuf`: what a pass that
    * reads a prompt scores the pages of a pool with before the layer attends.
    */
  private lazy val ready: Buf = backend.alloc(sized(maxBatch, qDim, "the queries"))
  private val kBuf: Buf = backend.alloc(sized(maxBatch, kvDim, "the keys"))
  private val vBuf: Buf = backend.alloc(sized(maxBatch, kvDim, "the values"))
  private val attn: Buf = backend.alloc(sized(maxBatch, qDim, "the attended states"))
  private val gate: Buf = optional(if dense then sized(maxBatch, ffnDim, "the feed-forward block") else 0)
  private val up: Buf   = optional(if dense then sized(maxBatch, ffnDim, "the feed-forward block") else 0)
  /** Queries with their gates as the projection puts them out, and the gates apart. */
  private val qGated: Buf  = optional(if gated then sized(sized(maxBatch, 2, "the gated queries"), qDim, "the gated queries") else 0)
  private val gateWidth  = Math.max(if gated then qDim else 0, gateRows)
  private val gateBuf: Buf = optional(if gateWidth > 0 then sized(maxBatch, gateWidth, "the attention gates") else 0)
  // Linear attention: queries, keys and values side by side; its gate; the two rates; its
  // output. A convolution uses the first and the last for its three vectors and its result.
  private val mixed: Buf    = optional(delta.fold(conv.fold(0)(_ => sized(sized(maxBatch, 3, "the convolution"), dim, "the convolution")))(shape => sized(maxBatch, shape.mixedDim, "the linear attention")))
  private val mixGate: Buf  = optional(delta.fold(0)(shape => sized(maxBatch, shape.valueDim, "the linear attention gate")))
  private val betaBuf: Buf  = optional(delta.fold(0)(shape => sized(maxBatch, shape.valueHeads, "the linear attention rates")))
  private val alphaBuf: Buf = optional(delta.fold(0)(shape => sized(maxBatch, shape.valueHeads, "the linear attention rates")))
  private lazy val aside: Buf = backend.alloc(sized(maxBatch, dim, "the aside states"))
  /** What the experts put out in a layer that has a dense block beside them or a shared expert. */
  private val routedOut: Buf = optional(if beside || shared.nonEmpty then sized(maxBatch, dim, "the experts' states") else 0)
  /** How much of the shared expert each row takes, before the sigmoid. */
  private val sharedGate: Buf = optional(if shared.exists(_.share.isDefined) then maxBatch else 0)
  private val mixOut: Buf   = optional(delta.fold(conv.fold(0)(_ => sized(maxBatch, dim, "the convolution")))(shape => sized(maxBatch, shape.valueDim, "the linear attention output")))

  // Inputs of their own for every layer (the small Gemma 4 models): per row, a vector for each
  // layer, side by side. One part is projected from the row's embedding; the models that
  // generate add one looked up by token, and halve both by the root of two.
  private val perLayerWidth          = perLayerInput.getOrElse(0)
  private val perLayerRow            = sized(layers, perLayerWidth, "the layers' own inputs")
  private val perLayerBuffered       = sized(maxBatch, perLayerRow, "the layers' own inputs")
  private val perLayer: Buf          = optional(perLayerBuffered)
  private val byToken                = weights.perLayer.exists(_.byToken.isDefined)
  private val perLayerLookedUp: Buf  = optional(if byToken then perLayerBuffered else 0)
  private val perLayerHost           = new Array[Float](if byToken then perLayerBuffered else 0)
  private val ofLayer: Buf           = optional(sized(maxBatch, perLayerWidth, "a layer's own input"))
  private val ofLayerGate: Buf       = optional(sized(maxBatch, perLayerWidth, "a layer's own input"))
  private val RootHalf               = (1.0 / Math.sqrt(2.0)).toFloat

  private val turnedInput: Buf = optional(weights.turned.fold(0)(t => sized(maxBatch, t.widest, "the turned input")))

  /** `out = x · wᵀ` for every `(w, out)`, with `x` of `n` rows of `width`: weights stored in a
    * turned basis get the input turned to match.
    */
  def multiply(x: Buf, n: Int, width: Int, wideScratch: => Buf = throw IllegalArgumentException("a turned product wider than one batch needs scratch"))(products: (backend.Weight, Buf)*): Unit =
    weights.turned match
      case None => backend.matmul(x, n)(products*)
      case Some(turned) =>
        val (rotated, plain) = products.partition((w, _) => turned.weights(w))
        if plain.nonEmpty then backend.matmul(x, n)(plain*)
        if rotated.nonEmpty then
          val scratch = if n <= maxBatch then turnedInput else wideScratch
          backend.hadamard(x, n, width, turned.block, turned.signs.get(width), scratch)
          backend.matmul(scratch, n)(rotated*)

  /** The same for the normalized rows of `x`, which are left in `h`. */
  private def normalized(x: Buf, norm: Option[backend.Weight], n: Int)(products: (backend.Weight, Buf)*): Unit = norm match
    // The rows of a model of several streams come from a mixer and are read as they are.
    case None => multiply(x, n, dim)(products*)
    case Some(gain) if weights.turned.isEmpty => backend.normalizedMatmul(x, gain, n, dim, normEps, h)(products*)
    case Some(gain) =>
      backend.rmsNorm(x, gain, n, dim, normEps, h)
      multiply(h, n, dim)(products*)

  private def normalizedOne(x: Buf, norm: Option[backend.Weight], n: Int)(w: backend.Weight, out: Buf): Unit = norm match
    case Some(gain) if !weights.turned.exists(_.weights(w)) => backend.normalizedMatmul(x, gain, n, dim, normEps, h)(w -> out)
    case _ => normalized(x, norm, n)(w -> out)

  private val streams = weights.streamed.map(Streams[backend.type](_, config, maxBatch, maxPass))
  private val looped  = weights.looped.map(Loop[backend.type](_, config, maxBatch, maxPass))
  private val indexing = config.indexer.filter(_ => backend.choosesBlocks).map(Indexing[backend.type](backend, _, maxBatch, config.ropeAxes))

  /** For a model of several streams, which hold their state for a whole pass (`Transformer.lengthenPasses`). The passes of a
    * looped model have their full length from the start.
    */
  def lengthen(rows: Int): Unit = streams.foreach(_.lengthen(rows))
  def longer(rows: Int): Seq[Long] = streams.toSeq.flatMap(_.longer(rows))

  /** The state of all streams after the layer at hand, for a test of a model that has several. */
  private[model] def residuals: Buf = streams.get.state
  /** What the host does for a sequence's next pass while the device is at work on this one. */
  private[model] def readAhead(coming: Array[Input]): Unit = streams.foreach(_.readAhead(coming))
  private[model] def streamState(n: Int): Option[Array[Float]] = streams.map(_.read(n))

  /** Layer `l` of a model of several streams, whose state `streams` keeps: `x` is given the
    * model's final states after the last layer.
    */
  private def streamed(streams: Streams[backend.type], l: Int, x: Buf, n: Int, batch: Batch, staged: Option[Attend]): Unit = streams.batch(batch.first, n) { s =>
    val b    = blocks(l)
    val read = s.enter(l, continued(batch.runs))
    b.mixer match
      case a: weights.Attention => attention(b, a, l, read, n, batch, adding = false, staged)
      case m: weights.Linear    => linear(b, m, read, n, batch.runs)
      case other                => throw IllegalStateException(s"a model of several streams with $other in layer $l")
    s.leave(h)
    val fed = s.enterFeedForward(l)
    b.ffn match
      case weights.Dense(gateW, upW, downW, hidden) =>
        multiply(fed, n, dim)(gateW -> gate, upW -> up)
        backend.gatedMatmul(gate, up, n, hidden, architecture.activation)(downW -> h)
      case weights.Routed(router, set, _) =>
        backend.expertFfn(fed, n, router, set, experts.fold(0)(_.used), architecture.activation, expertRouting, h)
      case other => throw IllegalStateException(s"a model of several streams with $other in layer $l")
    s.leaveFeedForward(l, h)
    if l == layers - 1 then s.finish(x)
  }

  /** Makes ready what the layers take besides the residual stream, for a pass whose embedded
    * rows are the first `n` of `x`: `token(row)` is the token of a row, and `None` for a row
    * that came from elsewhere, which counts as the padding token.
    */
  def begin(x: Buf, n: Int, token: Int => Option[Int], ngramRows: => Array[Int] = Array.emptyIntArray): Unit =
    streams.foreach(_.begin(x, n, ngramRows))
    // A looped model normalizes the embeddings of its tokens; a picture's rows are taken as they come.
    for loop <- looped do
      val rows = (0 until n).map(token(_).isDefined).runs
      if rows.forall(_.value) then loop.begin(x, n)
      else for of <- rows if of.value do backend.rmsNorm(x, loop.weights.embeddingGain, of.until - of.from, dim, normEps, x, first = of.from)
    for inputs <- weights.perLayer do
      require(n <= maxBatch, "a model with inputs for every layer reads a pass in one batch")
      // The projected part is normalized as if it had been divided by the root of the model's width.
      multiply(x, n, dim)(inputs.projection -> perLayer)
      backend.rmsNorm(perLayer, inputs.norm, n * layers, perLayerWidth, normEps * dim, perLayer)
      for byToken <- inputs.byToken do
        loop(n)(row => Dequant.row(byToken, token(row).getOrElse(0), perLayerHost, row * perLayerRow))
        val lookedUpScale = (Math.sqrt(perLayerWidth) * RootHalf).toFloat
        loop(n * perLayerRow)(i => perLayerHost(i) *= lookedUpScale)
        backend.write(perLayerLookedUp, perLayerHost, n * perLayerRow)
        backend.scale(perLayer, RootHalf, n * perLayerRow)
        backend.add(perLayer, perLayerLookedUp, n * perLayerRow)

  /** Layer `l` over the first `n` rows of the residual stream `x`. */
  type Attend = (Buf, Buf, Buf, Buf) => Unit
  def apply(l: Int, x: Buf, n: Int, runs: Seq[Run], fixed: Boolean = false, staged: Option[Attend] = None,
      stored: Option[weights.Borrowing] = None): Unit =
    apply(l, x, n, Batch(runs, fixed), staged, stored)

  def apply(l: Int, x: Buf, n: Int, batch: Batch, staged: Option[Attend], stored: Option[weights.Borrowing]): Unit = looped match
    case Some(loop) => loop.visit(l, x, n, batch.first, batch.runs.map(run => run.cache -> run.span), for run <- batch.runs; memory <- run.memory yield memory -> run.span)
    case None       => streams.fold(plain(l, x, n, batch, staged, stored))(streamed(_, l, x, n, batch, staged))

  private def plain(l: Int, x: Buf, n: Int, batch: Batch, staged: Option[Attend], stored: Option[weights.Borrowing]): Unit =
    import batch.{runs, fixed}
    val b = blocks(l - weights.first)
    // A sub-block ends with a product that is added to the residual stream. Where nothing
    // comes between the two (no normalization of what is added, no factor, weights in the
    // model's own basis) the backend adds as it multiplies: a step less, twice a layer.
    val plain  = weights.turned.isEmpty
    val direct = plain && b.attnPostNorm.isEmpty && residualScale == 1f
    val mixed  = stored.getOrElse(b.mixer) match
      case a: weights.Attention =>
        attention(b, a, l, x, n, batch, direct, staged)
        direct
      case s: weights.Borrowing =>
        borrowing(b, s, x, n, runs, fixed)
        false
      case m: weights.Linear =>
        linear(b, m, x, n, runs)
        false
      case c: weights.ShortConv =>
        shortConv(b, c, x, n, runs)
        false
    val postEps = postNormEps.getOrElse(normEps)
    if !mixed then
      if residualScale != 1f then backend.scale(h, residualScale, n * dim)
      backend.residual(x, h, n, dim, b.attnPostNorm, postEps)
    val outputScale = b.outputScale.getOrElse(1f)
    val straight    = plain && b.ffnPostNorm.isEmpty && residualScale == 1f && outputScale == 1f && b.ownInput.isEmpty
    val fed         = b.ffn match
      case d: weights.Dense =>
        normalized(x, b.ffnNorm, n)(d.gate -> gate, d.up -> up)
        if straight then backend.gatedMatmulAdding(gate, up, n, d.hidden, architecture.activation)(d.down, dim, x, h)
        else denseInto(d, n, plain)
        straight
      case weights.Beside(d, denseAfter, routed, before, after) =>
        normalized(x, b.ffnNorm, n)(d.gate -> gate, d.up -> up)
        denseInto(d, n, plain)
        backend.rmsNorm(h, denseAfter, n, dim, normEps, h)
        backend.rmsNorm(x, before, n, dim, normEps, routedOut)
        backend.expertFfn(routedOut, n, routed.router, routed.experts, experts.fold(0)(_.used), architecture.activation, expertRouting, routedOut)
        backend.residual(h, routedOut, n, dim, Some(after), normEps)
        false
      case weights.Routed(router, set, shared) =>
        val used = experts.fold(0)(_.used)
        val gain = b.ffnNorm.getOrElse(throw IllegalStateException("a routed feed-forward block without its norm"))
        shared match
          case None =>
            if straight then backend.expertBlock(x, gain, n, dim, normEps, h)(router, set, used, architecture.activation, expertRouting)
            else
              backend.rmsNorm(x, gain, n, dim, normEps, h)
              backend.expertFfn(h, n, router, set, used, architecture.activation, expertRouting, h)
            straight
          case Some(weights.Shared(d, share)) =>
            backend.rmsNorm(x, gain, n, dim, normEps, h)
            backend.expertFfn(h, n, router, set, used, architecture.activation, expertRouting, routedOut)
            multiply(h, n, dim)(Seq(d.gate -> gate, d.up -> up) ++ share.map(_ -> sharedGate)*)
            denseInto(d, n, plain)
            if share.isDefined then backend.gateBy(h, sharedGate, n, dim)
            backend.add(h, routedOut, n * dim)
            false
    if residualScale != 1f then backend.scale(h, residualScale, n * dim)
    b.ownInput match
      case None => if !fed then backend.residual(x, h, n, dim, b.ffnPostNorm, postEps, outputScale)
      case Some(own) =>
        backend.residual(x, h, n, dim, b.ffnPostNorm, postEps)
        // What the stream lets through of the layer's own input, projected back to its width.
        multiply(x, n, dim)(own.gate -> ofLayerGate)
        backend.columns(perLayer, n, perLayerRow, l * perLayerWidth, perLayerWidth, ofLayer)
        backend.gated(ofLayerGate, ofLayer, n * perLayerWidth, Activation.Gelu)
        multiply(ofLayerGate, n, perLayerWidth)(own.projection -> h)
        backend.residual(x, h, n, dim, Some(own.norm), postEps, outputScale)

  /** The rest of a dense block whose gate and up products are in `gate` and `up`: what it
    * puts out, into `h`.
    */
  private def denseInto(d: weights.Dense, n: Int, plain: Boolean): Unit =
    if plain then backend.gatedMatmul(gate, up, n, d.hidden, architecture.activation)(d.down -> h)
    else
      backend.gated(gate, up, n * d.hidden, architecture.activation)
      multiply(gate, n, d.hidden)(d.down -> h)

  /** Attention of layer `l` over the rows of `x`, into `h`, or `adding` to `x` itself. */
  private def attention(b: weights.Layer, a: weights.Attention, l: Int, x: Buf, n: Int, batch: Batch, adding: Boolean, staged: Option[Attend]): Unit =
    import a.shape.{headDim, kvHeads}
    val queries     = if a.gated then qGated else qBuf
    (a.v, b.attnNorm) match
      case (Some(v), Some(gain)) if weights.turned.isEmpty && !a.gated && a.headGate.isEmpty && a.biases.exists(_.isDefined) =>
        backend.normalizedBiasedQkv(x, gain, n, dim, normEps, h)(
          a.q -> queries, a.k -> kBuf, v -> vBuf, heads * headDim, kvHeads * headDim, a.biases)
      case _ =>
        val indexed     = indexer(a, batch.runs).toSeq.flatMap((ix, own) => Seq(own.key -> ix.keys) ++ Option.when(choosing(ix, batch.runs))(own.query -> ix.queries))
        val projections = Seq(a.q -> queries, a.k -> kBuf) ++ a.v.map(_ -> vBuf) ++ a.headGate.map(_ -> gateBuf) ++ indexed
        normalized(x, b.attnNorm, n)(projections*)
        if a.v.isEmpty then backend.copy(kBuf, 0, vBuf, 0, n * kvHeads * headDim)
        if a.gated then backend.unzip(queries, n * heads, headDim, qBuf, gateBuf)
        if a.biases.exists(_.isDefined) then backend.qkvBias(qBuf, kBuf, vBuf, n, heads * headDim, kvHeads * headDim, a.biases)
    staged.fold(attendHeads(a, l, n, batch, qBuf, kBuf, vBuf, attn))(_(qBuf, kBuf, vBuf, attn))
    if a.gated then backend.gateBy(attn, gateBuf, n * heads * headDim, 1)
    else if a.headGate.isDefined then
      val width = (heads * headDim) / a.gateRows
      backend.gateBy(attn, gateBuf, n * a.gateRows, width)
    if adding then a.outputBias match
      case Some(bias) => backend.biasedMatmulAdding(attn, n)(a.o, bias, dim, x, h)
      case None => backend.matmulAdding(attn, n)(a.o, dim, x, h)
    else
      multiply(attn, n, heads * headDim)(a.o -> h)
      a.outputBias.foreach(backend.addBias(h, _, n, dim))

  /** The key/value half of a whole Gemma text layer. All batches store their rows before
    * any query batch reads them. The query half then uses the ordinary KV-borrowing path.
    */
  def textKeys(l: Int, a: weights.Attention, x: Buf, span: Span, cache: backend.KvCache, slot: Int): Unit =
    val products = Seq(a.k -> kBuf) ++ a.v.map(_ -> vBuf)
    normalized(x, weights.blocks(l - weights.first).attnNorm, span.n)(products*)
    if a.v.isEmpty then backend.copy(kBuf, 0, vBuf, 0, span.n * a.shape.kvHeads * a.shape.headDim)
    backend.storeKeysValues(cache, slot, span, kBuf, vBuf, a.shape.kvHeads, a.shape.headDim, a.kNorm, unitGain, normEps,
      Rotation(a.frequencies, a.pairing))

  /** A streamed layer keeps its projections on the card and attends to the same host
    * cache a processor pass wrote, including across switches between consecutive passes.
    */
  def projected(l: Int, n: Int, runs: Seq[Run], fixed: Boolean, q: Buf, k: Buf, v: Buf, out: Buf): Unit =
    blocks(l - weights.first).mixer match
      case a: weights.Attention => attendHeads(a, l, n, Batch(runs, fixed), q, k, v, out)
      case _ => throw IllegalStateException("streaming requires a layer with its own attention")

  /** The half of `projected` that stays with the cache when the layer attends elsewhere
    * (`attendOver`): the keys and values a streamed layer projected are stored for its runs.
    */
  def keep(l: Int, runs: Seq[Run], k: Buf, v: Buf): Unit =
    blocks(l - weights.first).mixer match
      case a: weights.Attention =>
        for run <- runs do
          val rotation = Rotation(a.frequencies, a.pairing, run.places)
          def store(span: Span): Unit =
            backend.storeKeysValues(run.cache, l, span, k, v, a.shape.kvHeads, a.shape.headDim, a.kNorm, unitGain, normEps, rotation)
          if backend.kvFormat == KvCacheType.Q8 && run.places.isEmpty then CpuAttention.prepareRows(run.span)(store)
          else store(run.span)
      case _ => throw IllegalStateException("streaming requires a layer with its own attention")

  /** A streamed layer attends where its projections are, to keys and values the other
    * backend's cache holds: the queries of each run are made ready here and attend to the
    * rows given with the run, which `keep` has stored there before. `last`: the last run of
    * a batch of a fixed size; the rows behind it take their projections.
    */
  def attendOver(l: Int, n: Int, runs: Seq[(Run, HeldRows)], last: Option[Span], q: Buf, out: Buf): Unit =
    val over = backend.overRows.getOrElse(throw IllegalStateException("this backend attends to its own caches only"))
    blocks(l - weights.first).mixer match
      case a: weights.Attention =>
        import a.shape.{headDim, kvHeads, window}
        if restingQueryScale.isDefined then restingScales.get(a.shape).foreach(backend.gated(q, _, n * heads * headDim, Activation.Linear))
        for (run, rows) <- runs do
          backend.prepareQueries(q, run.span, heads, headDim, a.qNorm, normEps, Rotation(a.frequencies, a.pairing, run.places), rows.packed)
          over.attend(q, rows, run.span, Heads(heads, kvHeads, headDim, window), queryKeyScale, out, a.sinks)
        last.foreach(fillUnusedAttention(n, _, heads * headDim, q, out))
      case _ => throw IllegalStateException("streaming requires a layer with its own attention")

  /** For each row of a batch, one where a query component turns and the resting scale where
    * it does not (`ModelConfig.restingQueryScale`), in layers whose heads turn in part.
    */
  private val restingScales: Map[AttentionShape, Buf] =
    (for
      scale <- restingQueryScale.toSeq
      shape <- config.restingShapes
      front <- shape.rotated
    yield
      val width = heads * shape.headDim
      val elems = sized(maxBatch, width, "the resting query scales")
      val buf   = backend.alloc(elems)
      backend.write(buf, Array.tabulate(elems)(i => if i % shape.headDim < front then 1f else scale), elems)
      shape -> buf).toMap

  /** The indexer of an attention layer, where its sequences may outgrow what attention reads whole. */
  private def indexer(a: weights.Attention, runs: Seq[Run]) = indexing.zip(a.indexer).filter(_ => runs.forall(_.index.isDefined))
  /** Whether some row of the pass reads fewer blocks than its sequence has, so that the indexer chooses. */
  private def choosing(ix: Indexing[backend.type], runs: Seq[Run]) = !runs.forall(run => ix.readsWhole(run.span))

  private def attendHeads(a: weights.Attention, l: Int, n: Int, batch: Batch, q: Buf, k: Buf, v: Buf, out: Buf): Unit =
    import a.shape.{headDim, kvHeads, window}
    import batch.{runs, fixed}
    if restingQueryScale.isDefined then restingScales.get(a.shape).foreach(backend.gated(q, _, n * heads * headDim, Activation.Linear))
    // A stretch of several rows, a prompt being read, chooses the pages of its pool now,
    // before the layer attends; a stretch of one row, a token of an answer, scores them after
    // attention for the choice before the next pass.
    val reading = runs.filter(run => KvOut.inside(run.span.n) && run.pages.exists(_.pools(l)))
    if reading.nonEmpty then chooseInside(a, l, reading)
    // A sequence that may outgrow what its attention reads whole reads the blocks an indexer chooses.
    require(runs.forall(_.index.isDefined) || runs.forall(_.index.isEmpty), "sequences of one pass all read chosen blocks or none does: give them contexts on one side of what attention reads whole")
    // While each row still reads every block, it attends as any other; the indexer keeps its keys.
    val indexed = indexer(a, runs)
    val chosen  = indexed.filter((ix, _) => choosing(ix, runs))
    if chosen.isEmpty then for (ix, own) <- indexed; run <- runs do
      ix.keep(own.slot, Rotation(a.frequencies, a.pairing, run.places), own.keyGain, run.index.get, run.span, normEps, run.firsts)
    for (ix, own) <- chosen; run <- runs do
      ix.attend(l, own.slot, Rotation(a.frequencies, a.pairing, run.places), (a.qNorm, a.kNorm, own.keyGain, own.queryGain), run.cache, run.index.get, run.span,
        heads, kvHeads, headDim, unitGain, normEps, queryKeyScale, q, k, v, out, run.firsts)
    for attend <- batch.attention if chosen.isEmpty do
      attend(
        q, k, v, out, l, heads, kvHeads, headDim,
        a.frequencies, a.pairing, a.qNorm, a.kNorm, unitGain, normEps, queryKeyScale, window, a.sinks, attentionSoftCap,
      )
    // The queries are made ready now, as attention took them.
    for run <- runs if !KvOut.inside(run.span.n); pages <- run.pages do
      pages.out.score(q, l, run.span.row0, 1, heads, kvHeads, headDim, queryKeyScale, attentionSoftCap)
    if fixed then fillUnusedAttention(n, runs.last.span, heads * headDim, q, out)

  /** The choice of the pages of layer `l` inside a pass, for the stretches of `reading`, each
    * of several rows of a sequence with pages out of its pool: the queries of each, made ready
    * apart as attention will make them, score the pages (`KvOut.choosing` says which rows),
    * and then each sequence brings back the pages they want most (`PoolPages.choose`), once
    * however many of its stretches the pass holds. Rows of the pass lie behind the pool, so
    * pages that change slots change none of them.
    */
  private def chooseInside(a: weights.Attention, l: Int, reading: Seq[Run]): Unit =
    import a.shape.{headDim, kvHeads}
    val width = heads * headDim
    for run <- reading; pages <- run.pages do
      val span = run.span
      backend.copy(qBuf, span.row0 * width, ready, span.row0 * width, span.n * width)
      backend.prepareQueries(ready, span, heads, headDim, a.qNorm, normEps, Rotation(a.frequencies, a.pairing, run.places))
      for piece <- KvOut.choosing(span.n) do
        pages.out.score(ready, l, span.row0 + piece.first, piece.count, heads, kvHeads, headDim, queryKeyScale, attentionSoftCap)
    for pages <- reading.flatMap(_.pages).distinct do pages.choose(l)

  /** Attention with queries of this layer over the keys and values an earlier layer cached. */
  private def borrowing(b: weights.Layer, s: weights.Borrowing, x: Buf, n: Int, runs: Seq[Run], fixed: Boolean): Unit =
    import s.shape.{headDim, kvHeads, window}
    normalizedOne(x, b.attnNorm, n)(s.q, qBuf)
    for run <- runs do
      backend.prepareQueries(qBuf, run.span, heads, headDim, s.qNorm, normEps, Rotation(s.frequencies, s.pairing, run.places))
      backend.attention(qBuf, run.cache, s.from, run.span, heads, kvHeads, headDim, queryKeyScale, window, attn, cap = attentionSoftCap)
    if fixed then fillUnusedAttention(n, runs.last.span, heads * headDim)
    multiply(attn, n, heads * headDim)(s.o -> h)

  /** Turns the keys of the first `rows` rows of a sequence on by `by` positions, in every
    * layer that caches keys of its own and still holds them: the beginning of a sequence then
    * stands right before what is left of it when rows were taken out behind it
    * (`SessionCache`). A ring of `layout` that has gone round since holds none of them, but
    * where nothing came after them (`used` is `rows`) all it holds is of them.
    */
  def turnFirst(cache: backend.KvCache, layout: KvLayout, rows: Int, by: Int, used: Int): Unit =
    for (b, index) <- blocks.zipWithIndex; l = index + weights.first; layer = layout.layers(l) if layer.width > 0 do
      val present = if used <= layer.capacity then rows else if rows >= used then layer.capacity else 0
      b.mixer match
        case a: weights.Attention if present > 0 =>
          backend.turnKv(cache, l, 0, present, a.shape.kvHeads, a.shape.headDim, Rotation(a.frequencies, a.pairing), by)
        case _ => ()

  /** Padding participates only in row-wise math. Use initialized projections for those rows. */
  private def fillUnusedAttention(n: Int, last: Span, width: Int, q: Buf = qBuf, out: Buf = attn): Unit =
    val used = last.row0 + last.n
    if used < n then backend.copy(q, used * width, out, used * width, (n - used) * width)

  /** The decision head of a model that has one, over the first `n` rows of the model's final
    * states `x`, for questions of kind `kind`: every block is attention without positions,
    * each row seeing all of its stretch, and a feed-forward block with ReLU.
    */
  def head(x: Buf, n: Int, runs: Seq[Run], kind: Int): Unit =
    for own <- weights.head do
      val (headDim, eps) = (dim / heads, layerNormEps)
      val attend = backend.attentionBatch(runs.map(run => backend.Sequence(run.cache, run.span, None)))
      backend.addBias(x, own.kinds(kind), n, dim)
      for (b, i) <- own.blocks.zipWithIndex do
        backend.layerNorm(x, b.attnNorm, b.attnNormBias, n, dim, eps, h)
        multiply(h, n, dim)(b.qkv -> mixed)
        backend.addBias(mixed, b.qkvBias, n, 3 * dim)
        for (part, to) <- Seq(qBuf, kBuf, vBuf).zipWithIndex do backend.columns(mixed, n, 3 * dim, to * dim, dim, part)
        attend(
          qBuf, kBuf, vBuf, attn, layers + i, heads, heads, headDim,
          still, architecture.ropePairing, None, None, None, eps, (1.0 / Math.sqrt(headDim)).toFloat, ModelConfig.Unlimited, None, None,
        )
        multiply(attn, n, dim)(b.o -> h)
        backend.addBias(h, b.oBias, n, dim)
        backend.add(x, h, n * dim)
        backend.layerNorm(x, b.ffnNorm, b.ffnNormBias, n, dim, eps, h)
        multiply(h, n, dim)(b.up -> up)
        backend.addBias(up, b.upBias, n, b.hidden)
        backend.activate(up, n * b.hidden, Activation.Relu)
        multiply(up, n, b.hidden)(b.down -> h)
        backend.addBias(h, b.downBias, n, dim)
        backend.add(x, h, n * dim)

  /** No turning with position: the frequencies of a head that has none. */
  private val still = new Array[Double](dim / heads / 2)

  /** The runs with what the layers that are not attention remember of their sequences. */
  private def continued(runs: Seq[Run]): Seq[backend.Continued] = for run <- runs; memory <- run.memory yield backend.Continued(memory, run.span)

  /** Linear attention over the rows of `x`, into `h`: every sequence by its own memory. */
  private def linear(b: weights.Layer, m: weights.Linear, x: Buf, n: Int, runs: Seq[Run]): Unit =
    val shape = delta.getOrElse(throw IllegalStateException("linear attention without its sizes"))
    normalized(x, b.attnNorm, n)(m.mixed -> mixed, m.gate -> mixGate, m.beta -> betaBuf, m.alpha -> alphaBuf)
    backend.deltaNet(mixed, mixGate, betaBuf, alphaBuf, continued(runs), m.slot, m.rule, shape, normEps, mixOut)
    multiply(mixOut, n, shape.valueDim)(m.out -> h)

  /** LFM's convolution over the rows of `x`, into `h`: every sequence by its own memory. */
  private def shortConv(b: weights.Layer, c: weights.ShortConv, x: Buf, n: Int, runs: Seq[Run]): Unit =
    val kernel = conv.getOrElse(throw IllegalStateException("a convolution without its size"))
    normalizedOne(x, b.attnNorm, n)(c.in, mixed)
    if runs.exists(_.tails.nonEmpty) then
      for run <- runs; memory <- run.memory do run.tails match
        case Some(tails) => sourceConv(c, run.span, memory, tails, kernel)
        case None => backend.shortConv(mixed, Seq(backend.Continued(memory, run.span)), c.slot, c.taps, dim, kernel, mixOut)
    else convolve(c, runs, kernel)
    multiply(mixOut, n, dim)(c.out -> h)

  private lazy val joinedRows = Math.addExact(maxBatch, conv.fold(0)(kernel => (kernel - 1) / 2))
  private lazy val joinedInput = backend.alloc(sized(joinedRows, 3 * dim, "the convolution input with left context"))
  private lazy val joinedOutput = backend.alloc(sized(joinedRows, dim, "the convolution output with left context"))

  private def sourceConv(c: weights.ShortConv, span: Span, memory: backend.Memory, tails: ConvTails, kernel: Int): Unit =
    val width = 3 * dim
    val prefix = tails.bySlot.get(c.slot).filter(_.end == span.pos0)
    val previous = prefix.fold(0)(_.values.length / width)
    val (input, first) = prefix match
      case None =>
        backend.shortConv(mixed, Seq(backend.Continued(memory, span)), c.slot, c.taps, dim, kernel, mixOut)
        (mixed, span.row0)
      case Some(tail) =>
        backend.write(joinedInput, tail.values, tail.values.length)
        backend.copy(mixed, span.row0 * width, joinedInput, tail.values.length, span.n * width)
        val whole = Span(0, previous + span.n, span.pos0 - previous, causal = false)
        backend.shortConv(joinedInput, Seq(backend.Continued(memory, whole)), c.slot, c.taps, dim, kernel, joinedOutput)
        backend.copy(joinedOutput, previous * dim, mixOut, span.row0 * dim, span.n * dim)
        (joinedInput, 0)
    val kept = ((kernel - 1) / 2).min(previous + span.n)
    val tail = new Array[Float](kept * width)
    backend.read(input, (first + previous + span.n - kept) * width, tail)
    tails.bySlot(c.slot) = ConvTail(span.pos0 + span.n, tail)

  private def convolve(c: weights.ShortConv, runs: Seq[Run], kernel: Int): Unit =
    // Stretches that are each read as a whole and follow one another in a sequence: a later
    // one reads the end of the one before it, which does not read on into it. They are
    // convolved as one, and the last rows of each but the last once more without what follows.
    val followed = runs.zip(runs.drop(1)).collect {
      case (before, after) if !before.span.causal && !after.span.causal && before.memory.isDefined && before.memory == after.memory && after.span.row0 == before.span.row0 + before.span.n => before
    }
    if followed.isEmpty then backend.shortConv(mixed, continued(runs), c.slot, c.taps, dim, kernel, mixOut)
    else
      // `followed` holds the stretches as they were, and a chain of them becomes one.
      val joined = runs.chained((before, _) => followed.contains(before))((whole, next) => whole.copy(span = whole.span.copy(n = whole.span.n + next.span.n)))
      backend.shortConv(mixed, continued(joined), c.slot, c.taps, dim, kernel, mixOut)
      val reach = (kernel - 1) / 2
      for before <- followed; memory <- before.memory do
        val end   = before.span.row0 + before.span.n
        val start = Math.max(before.span.row0, end - 2 * reach)
        val keep  = Math.max(before.span.row0, end - reach)
        backend.shortConv(mixed, Seq(backend.Continued(memory, Span(start, end - start, before.span.pos0 + start - before.span.row0, causal = false))), c.slot, c.taps, dim, kernel, aside)
        backend.copy(aside, keep * dim, mixOut, keep * dim, (end - keep) * dim)
