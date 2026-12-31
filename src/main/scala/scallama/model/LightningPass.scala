package scallama.model

import scallama.backend.{Activation, Backend}

/** One operation and one residual addition per physical block. The Mamba projections share
  * scratch buffers with the up and down products of the experts.
  */
private[model] final class LightningPass[B <: Backend & Singleton, S <: Layers[B]](val stack: S, config: ModelConfig, batch: Int):
  import stack.{backend, h, qBuf, kBuf, vBuf, attn}
  import backend.Buf
  import config.{dim, normEps}
  private val weights = stack.weights.lightningWeights.get
  private val shape = weights.shape.mamba
  private val shared = config.sharedExpertWidth.get
  // The prediction block has no Mamba part and needs no room for one.
  private val recurrent = config.recurrent.contains(true)
  private def scratch(width: Int) = backend.alloc(stack.sized(batch, width, "Lightning scratch"))
  private def scratch(width: Int, mamba: Int): Buf = scratch(if recurrent then width.max(mamba) else width)
  private val projected = scratch(shared, shape.projected)
  private val result = scratch(dim, shape.inner)
  // The routed experts' rows and their mix, where the experts have a width of their own.
  private val latent = weights.shape.latent.map(width => (scratch(width), scratch(width)))

  def layer(l: Int, x: Buf, n: Int, batch: stack.Batch): Unit =
    val branch = weights.layers(l)
    backend.rmsNorm(x, branch.norm, n, dim, normEps, h)
    branch match
      case m: weights.Mamba =>
        backend.matmul(h, n)(m.input -> projected)
        val runs = batch.runs.map(r => backend.Continued(r.memory.get, r.span))
        backend.mamba(projected, runs, m.slot, m.rule, shape, normEps, result)
        backend.matmul(result, n)(m.output -> h)
      case a: weights.Attention =>
        val heads = config.attention(l)
        backend.matmul(h, n)(a.q -> qBuf, a.k -> kBuf, a.v -> vBuf)
        // K and Q stay in the order the file stores them. No coordinate depends on the position.
        for run <- batch.runs do
          backend.kvStore(run.cache, l, run.span, kBuf, vBuf)
          backend.attention(qBuf, run.cache, l, run.span, config.heads, heads.kvHeads, heads.headDim,
            config.queryKeyScale, heads.window, attn)
        backend.matmul(attn, n)(a.output -> h)
      case e: weights.Experts =>
        e.latent.zip(latent) match
          case None =>
            e.products(h, e.router, n, result)
            backend.matmul(h, n)(e.up -> projected)
          case Some((projection, (rows, mix))) =>
            backend.matmul(h, n)(projection.compress -> rows, e.up -> projected)
            e.products(rows, h, e.router, n, mix)
            backend.matmul(mix, n)(projection.expand -> result)
        backend.gated(projected, projected, n * shared, Activation.Relu)
        backend.matmul(projected, n)(e.down -> h)
        backend.add(h, result, n * dim)
    backend.add(x, h, n * dim)
