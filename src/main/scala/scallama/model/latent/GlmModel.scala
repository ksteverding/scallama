package scallama.model.latent

import scallama.VectorModule
import scallama.backend.{Activation, Closing, CpuBackend, ExpertGating, ExpertRouting, Routing}
import scallama.cpu.{DenseProducts, ExpertKernel}
import scallama.model.Transformer.MaxLogitRows
import scallama.gguf.GgufFile
import java.util.Arrays
import scala.annotation.tailrec

private[model] final case class GlmInput(cache: GlmCache, tokens: IndexedSeq[Int])
private[latent] final case class GlmRun(cache: GlmCache, first: Int, count: Int)

/** One row per input token in the logits and in each block's final residual. */
private[model] final case class GlmResult(logits: Array[Float], layers: IndexedSeq[Array[Float]])

private[model] object GlmModel:
  /** The file owns all the mapped weights. Keep it open until the model is closed. */
  def load(file: GgufFile): GlmModel =
    val c = GlmConfig.fromGguf(file)
    GlmWeights.validate(file, c)
    VectorModule.demand(VectorModule.ComputePlace.Processor(products = true, experts = true), "GLM-4.7-Flash")
    Closing.constructing { acquire =>
      // The file stores the per-head matrices as 3D tensors. The product workers
      // see one 2D slice at a time and need room for those input widths too.
      val cpu = acquire(Closing.constructing { creating =>
        val products = creating(DenseProducts.mapped(file.tensors.values, minWidth = c.plain.max(c.rank)))(_.close())
        CpuBackend(products = Some(products))
      })(_.close())
      val weights = GlmWeights.load(file, c, cpu)
      // All routed layers have the same shape. Read selected experts one row at
      // a time with the scalar CPU reduction, without caching decoded matrices.
      val shape = weights.blocks(1).routed.get.experts
      val kernel = acquire(ExpertKernel(shape, MaxLogitRows, c.used, vectorized = false))(_.close())
      new GlmModel(c, cpu, weights, kernel)
    }

/** Processor reference for the split projections of GLM-4.7-Flash.
  * One thread owns the model and all the sequences which share its weights.
  */
private[model] final class GlmModel private (val config: GlmConfig, cpu: CpuBackend, weights: GlmWeights,
    kernel: ExpertKernel) extends AutoCloseable:
  import config.*
  private val attention = CpuLatent(cpu, config)
  private val routing = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = scale)

  def close(): Unit = Closing.inOrder(() => kernel.close(), () => cpu.close())
  def newCache(): GlmCache = GlmCache(config, context)

  def forward(cache: GlmCache, tokens: IndexedSeq[Int]): GlmResult =
    together(Vector(GlmInput(cache, tokens))).head

  /** Batch the matrix products across sequences. The attention mask, pages
    * and rotary positions belong to each sequence separately.
    */
  def together(requests: IndexedSeq[GlmInput]): IndexedSeq[GlmResult] =
    require(requests.nonEmpty && requests.map(_.cache).distinct.size == requests.size, "expected distinct GLM sequences")
    require(requests.iterator.map(_.tokens.size.toLong).sum <= MaxLogitRows,
      s"GLM traces hold at most $MaxLogitRows rows in total. Use eval for longer prompts.")
    requests.foreach(check)
    val offsets = requests.scanLeft(0)((at, r) => Math.addExact(at, r.tokens.size))
    val runs = requests.indices.map(i => GlmRun(requests(i).cache, offsets(i), requests(i).tokens.size))
    val ids = requests.iterator.flatMap(_.tokens).toArray
    val n = offsets.last
    appending(requests.map(_.cache)) {
      runs.foreach(r => r.cache.prepare(r.count))
      val x = embed(ids)
      val states = weights.blocks.indices.scanLeft(x)((in, i) => block(i, in, n, runs)).tail
      val logits = predict(states.last, n)
      val results = runs.map { run =>
        def rows(a: Array[Float], width: Int): Array[Float] =
          if run.count == n then a else Arrays.copyOfRange(a, run.first * width, (run.first + run.count) * width)
        GlmResult(rows(logits, vocab), states.map(rows(_, dim)))
      }
      runs.foreach(r => r.cache.commit(r.count))
      results
    }

  /** Score only the last position. Bound the temporary rows even when the
    * vocabulary and the input are large. No earlier layer outputs are kept.
    */
  def eval(cache: GlmCache, tokens: IndexedSeq[Int]): Array[Float] =
    check(GlmInput(cache, tokens))
    @tailrec def read(first: Int): Array[Float] =
      val n = (tokens.size - first).min(MaxLogitRows)
      val runs = Vector(GlmRun(cache, 0, n))
      val x = embed(tokens.slice(first, first + n).toArray)
      cache.prepare(n)
      val last = weights.blocks.indices.foldLeft(x)((in, i) => block(i, in, n, runs))
      cache.commit(n)
      if first + n == tokens.size then predict(last.takeRight(dim), 1)
      else read(first + n)
    appending(Vector(cache))(read(0))

  private def check(r: GlmInput): Unit =
    require(r.cache.config eq config, "a GLM cache belongs to the model that made it")
    require(r.tokens.nonEmpty && r.tokens.forall(t => t >= 0 && t < vocab), "expected GLM token IDs in the vocabulary")
    require(r.tokens.size <= r.cache.capacity - r.cache.length, "GLM sequence exceeds the available context")

  private def appending[A](caches: IndexedSeq[GlmCache])(compute: => A): A =
    Closing.constructing { acquire =>
      caches.foreach(cache => acquire(cache.checkpoint())(undo => undo()))
      compute
    }

  private def embed(ids: Array[Int]): Array[Float] =
    val x = cpu.alloc(Math.multiplyExact(ids.length, dim))
    cpu.lookUp(weights.embedding, ids, ids.length, x)
    x

  private def predict(x: Array[Float], n: Int): Array[Float] =
    val normed = cpu.alloc(x.length)
    cpu.rmsNorm(x, weights.norm, n, dim, eps, normed)
    val logits = cpu.alloc(Math.multiplyExact(n, vocab))
    cpu.matmul(normed, n)(weights.output -> logits)
    logits

  private def block(i: Int, x: Array[Float], n: Int, runs: IndexedSeq[GlmRun]): Array[Float] =
    val w = weights.blocks(i)
    val normed = cpu.alloc(x.length)
    cpu.rmsNorm(x, w.attnNorm, n, dim, eps, normed)
    val y = attention(i, w.attention, normed, n, runs)
    cpu.add(y, x, x.length)
    cpu.rmsNorm(y, w.ffnNorm, n, dim, eps, normed)

    // The shared expert uses the same input as the router and always has weight one.
    val width = w.ffn.gate.rows
    val gate = cpu.alloc(Math.multiplyExact(n, width))
    val up = cpu.alloc(gate.length)
    val out = cpu.alloc(x.length)
    cpu.matmul(normed, n)(w.ffn.gate -> gate, w.ffn.up -> up)
    cpu.gatedMatmulAdding(gate, up, n, width, Activation.Silu)(w.ffn.down, dim, y, out)
    w.routed.foreach { r =>
      val scores = cpu.alloc(Math.multiplyExact(n, experts))
      cpu.matmul(normed, n)(r.router -> scores)
      val routes = Routing.select(scores, n, experts, used, routing, r.experts.choice)
      kernel.layer(r.experts, normed, n, routes, Activation.Silu, y)
    }
    y
