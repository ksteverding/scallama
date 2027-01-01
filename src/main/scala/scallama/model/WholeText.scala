package scallama.model

import scallama.Sizes
import scallama.loop
import scallama.backend.{Backend, Span}

private[model] final case class TextRows(span: Span, embedded: Array[Float], residual: Array[Float], token: Int => Int):
  def count: Int = span.n

/** Gemma reads a complete text at each layer. Its row-wise operations fit an ordinary
  * decoder batch. Across batches, only the residual rows and the layer's complete KV stay.
  */
private[model] final class WholeText[B <: Backend & Singleton, S <: Layers[B]](val stack: S, config: ModelConfig, batch: Int):
  import stack.{backend, weights}
  import backend.Buf
  import config.{dim, layers}

  private lazy val projectedRows = backend.alloc(stack.sized(batch, config.projected.getOrElse(dim), "the projected states"))

  if backend.splitting && weights.projection.nonEmpty then { val _ = projectedRows }

  /** The normalized, optionally projected final states of one batch of `n` rows, from row `first` on. */
  def read(x: Buf, n: Int, projected: Boolean, first: Int = 0): Array[Float] =
    weights.outNorm.foreach(backend.rmsNorm(x, _, n, dim, config.normEps, x))
    val width = if projected then weights.projectionWidth else dim
    val result = weights.projection.filter(_ => projected) match
      case None => x
      case Some((matrix, bias)) =>
        stack.multiply(x, n, dim)(matrix -> projectedRows)
        bias.foreach(backend.addBias(projectedRows, _, n, width))
        projectedRows
    backend.readArray(result, first * width, (n - first) * width)

  /** A one-shot embedding needs one KV plane per width, plus any earlier planes that a
    * borrowing layer still needs. No allocation is sized from the trained context.
    */
  def independent(x: Buf, inputs: Array[Input], projected: Boolean): Array[Float] =
    val groups = WholeText.cacheGroups(config).toVector
    val slots = groups.zipWithIndex.flatMap { case ((_, members), i) => members.map(_ -> i) }.toMap
    val cache = backend.kvCache(inputs.length, groups.map(_._1._1))
    try states(x, inputs, projected)(advance(x, _, 0 until layers, cache, slots))
    finally backend.releaseKv(cache)

  def states(x: Buf, inputs: Array[Input], projected: Boolean)(run: IndexedSeq[TextRows] => Unit): Array[Float] =
    val batches = (0 until inputs.length by batch).map { first =>
      scallama.EmbeddingCancellation.check()
      val count = batch.min(inputs.length - first)
      val span = Span(0, count, first, causal = false, textEnd = Some(inputs.length))
      def token(i: Int): Int = inputs(first + i).fold(identity)((_, _) => throw IllegalArgumentException("embedding requires text"))
      val embedded = new Array[Float](Sizes.elements(count, dim))
      loop(count)(i => weights.embed(token(i), embedded, i * dim))
      TextRows(span, embedded, if weights.perLayer.nonEmpty then embedded.clone() else embedded, token)
    }
    run(batches)
    val width = if projected then weights.projectionWidth else dim
    val states = new Array[Float](Math.multiplyExact(inputs.length, width))
    batches.foreach { rows =>
      scallama.EmbeddingCancellation.check()
      backend.write(x, rows.residual, rows.residual.length)
      val out = read(x, rows.count, projected)
      System.arraycopy(out, 0, states, rows.span.pos0 * width, out.length)
    }
    states

  def advance(x: Buf, batches: IndexedSeq[TextRows], indices: Range, cache: backend.KvCache, slot: Int => Int,
      select: Int => Unit = _ => ()): Unit =
    for l <- indices do
      select(l)
      val reader = weights.blocks(l - weights.first).mixer match
        case a: weights.Attention =>
          require(!a.gated && a.headGate.isEmpty && a.biases.forall(_.isEmpty) && a.outputBias.isEmpty && a.sinks.isEmpty,
            "unsupported Gemma embedding attention projections")
          batches.foreach { rows =>
            scallama.EmbeddingCancellation.check()
            backend.write(x, rows.residual, rows.residual.length)
            stack.textKeys(l, a, x, rows.span, cache, slot(l))
          }
          weights.Borrowing(a.shape, a.q, a.qNorm, a.o, a.frequencies, a.pairing, slot(l))
        case a: weights.Borrowing => a.copy(from = slot(a.from))
        case _ => throw IllegalArgumentException("whole-text embeddings require attention at every layer")
      batches.foreach { rows =>
        scallama.EmbeddingCancellation.check()
        if weights.perLayer.nonEmpty then
          backend.write(x, rows.embedded, rows.embedded.length)
          stack.begin(x, rows.count, i => Some(rows.token(i)))
        backend.write(x, rows.residual, rows.residual.length)
        stack(l, x, rows.count, Seq(stack.Run(cache, None, rows.span, None)), stored = Some(reader))
        backend.read(x, 0, rows.residual)
      }

private[scallama] object WholeText:
  /** Unborrowed planes of the same width can share storage. */
  def cacheGroups(config: ModelConfig) =
    val owners = config.attention.indices.filter(config.attention(_).borrowed.isEmpty)
    val borrowed = config.attention.flatMap(_.borrowed).toSet
    val widths = config.kvWidths
    owners.groupBy(l => (widths(l), Option.when(borrowed(l))(l)))
