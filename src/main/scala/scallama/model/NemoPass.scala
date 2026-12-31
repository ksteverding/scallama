package scallama.model

import scallama.model.NemoConfig.StreamCount
import scallama.backend.{Backend, StreamSize}

/** A pass keeps the three residual streams between layers. Each batch owns a slice of them.
  * It borrows the ordinary layer scratch for its projections and recurrent updates.
  */
private[model] final class NemoPass[B <: Backend & Singleton, S <: Layers[B]](val stack: S, config: ModelConfig, batch: Int, pass: Int):
  import stack.{backend, qBuf, kBuf, vBuf, mixed, mixGate, alphaBuf, betaBuf, mixOut, attn, h}
  import backend.Buf
  import config.{dim, normEps, layerNormEps}
  private val weights = stack.weights.nano.get
  import weights.{delta, experts, index, shape}
  private val ops = backend.nemoOps.get
  private val size = StreamSize(StreamCount, dim)
  val state: Buf = backend.alloc(Math.multiplyExact(pass, Math.multiplyExact(StreamCount, dim)))
  private def scratch(width: Int): Buf = backend.alloc(Math.multiplyExact(batch, width))
  private val input = scratch(dim)
  private val shortcut = scratch(dim)
  private val scores = scratch(index.heads.max(experts.count))
  private val latent = scratch(shape.latent)
  private val routed = scratch(shape.latent)
  private val up = scratch(config.ffnDim)

  def begin(x: Buf, n: Int): Unit = backend.spread(x, n, size, state)

  def read(n: Int): Array[Float] =
    backend.readArray(state, 0, n * size.width)

  /** Combines the three streams of `count` rows from `first` onwards with the output read
    * weights into `input`, without changing `state`. Used by the logit lens on intermediate layers.
    */
  private[model] def mixOutput(first: Int, count: Int): Buf =
    require(count >= 1 && count <= batch && first >= 0 && first + count <= pass)
    ops.read(state, first, count, dim, weights.head, input)
    input

  def layer(l: Int, x: Buf, n: Int, part: stack.Batch)(afterMixer: => Unit): Unit =
    val first = part.first.getOrElse(0)
    val w = weights.layers(l)
    def enter(source: weights.Read, to: Buf): Unit =
      ops.read(state, first, n, dim, source.weights, to)
      backend.rmsNorm(to, source.norm, n, dim, normEps, to)
    def leave(streams: weights.Streams): Unit =
      ops.write(state, first, n, dim, streams.mix, streams.write, h)

    enter(w.input.read, input)
    // The router and the latent projection both read the streams before the mixer writes to them.
    w.feed.flatMap(_.routed).foreach(r => enter(r.read, shortcut))
    w.mixer match
      case r: weights.Recurrent => recurrent(r, n, part)
      case a: weights.Attention => attend(l, a, n, part)
    leave(w.input)
    afterMixer
    for f <- w.feed do
      enter(f.streams.read, input)
      backend.matmul(input, n)(f.up -> up)
      ops.squaredRelu(up, n * f.hidden)
      backend.matmul(up, n)(f.down -> h)
      for r <- f.routed do
        ops.router(shortcut, n, r.router, scores)
        backend.matmul(shortcut, n)(r.compress -> latent)
        r.products(latent, scores, n, routed)
        backend.rmsNorm(routed, r.norm, n, shape.latent, normEps, routed)
        backend.matmul(routed, n)(r.expand -> input)
        backend.add(h, input, n * dim)
      leave(f.streams)
    // The common output layer applies output_norm.
    if l == config.layers - 1 then ops.read(state, first, n, dim, weights.head, x)

  private def recurrent(r: weights.Recurrent, n: Int, part: stack.Batch): Unit =
    val p = r.project
    backend.matmul(input, n)(p.q -> qBuf, p.k -> kBuf, p.v -> vBuf, r.gate -> mixGate, r.alpha -> alphaBuf, r.beta -> betaBuf)
    ops.pack(qBuf, kBuf, vBuf, n, delta, mixed)
    val runs = part.runs.map(run => backend.Continued(run.memory.get, run.span))
    backend.deltaNet(mixed, mixGate, betaBuf, alphaBuf, runs, r.slot, r.rule, delta, normEps, mixOut)
    backend.matmul(mixOut, n)(p.out -> h)

  private def attend(l: Int, a: weights.Attention, n: Int, part: stack.Batch): Unit =
    val p = a.project
    val ix = stack.indexing.get
    val width = config.attention(l).headDim
    backend.matmul(input, n)(p.q -> qBuf, p.k -> kBuf, p.v -> vBuf)
    if part.runs.exists(_.index.isDefined) then
      backend.layerNorm(input, a.queryNorm.gain, a.queryNorm.bias, n, dim, layerNormEps, h)
      backend.matmul(h, n)(a.query -> ix.queries)
      backend.matmul(input, n)(a.key -> ix.keys, a.scores -> scores)
      backend.layerNorm(ix.keys, a.keyNorm.gain, a.keyNorm.bias, n, index.headDim, layerNormEps, ix.keys)
    for run <- part.runs do
      val span = run.span
      backend.kvStore(run.cache, l, span, kBuf, vBuf)
      run.index match
        case Some(memory) =>
          ops.choose(ix.keys, ix.queries, scores, memory, span, a.slot, ix.choice, ix.chosen)
        case None => ops.prefix(span, ix.choice, ix.chosen)
      backend.attendChosen(qBuf, run.cache, l, span, config.heads, 1, width, config.queryKeyScale, ix.chosen, ix.choice, attn)
    backend.matmul(attn, n)(p.out -> h)
