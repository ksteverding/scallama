package scallama.model.latent

import scallama.{dot, loop, sumOf}
import scallama.backend.{CpuBackend, RopePairing, Span}
import java.util.Arrays
import scala.annotation.tailrec

/** GLM attention keeps one latent vector and one rotary key per token, shared by all heads.
  * Each head projects the query into that space and expands only the weighted latent vector.
  */
private[latent] final class CpuLatent(cpu: CpuBackend, c: GlmConfig):
  // The publisher fixes epsilon for both low-rank projections independently of the block norms.
  private val epsA = 1e-6f
  private val queryWidth = Math.multiplyExact(c.heads, c.keyWidth)
  private val outputWidth = Math.multiplyExact(c.heads, c.value)
  // Projecting the query leaves the scale of the expanded key unchanged.
  private val scoreScale = 1.0 / Math.sqrt(c.keyWidth)

  private def rows(n: Int, width: Int): Array[Float] = cpu.alloc(Math.multiplyExact(n, width))

  def apply(layer: Int, w: GlmAttention, x: Array[Float], n: Int, runs: IndexedSeq[GlmRun]): Array[Float] =
    val qa = rows(n, c.queryRank)
    val kv = rows(n, c.rowWidth)
    cpu.matmul(x, n)(w.qa -> qa, w.kv -> kv)
    store(layer, w, kv, n, runs)
    cpu.rmsNorm(qa, w.qaNorm, n, c.queryRank, epsA, qa)
    val q = rows(n, queryWidth)
    cpu.matmul(qa, n)(w.qb -> q)
    val heads = Heads(layer, q, n, runs).concatenate(w)
    val out = rows(n, c.dim)
    cpu.matmul(heads, n)(w.output -> out)
    out

  /** A cut can leave a sequence's absolute positions ahead of its physical cache rows. */
  private def rotatedTails(x: Array[Float], n: Int, heads: Int, width: Int, runs: IndexedSeq[GlmRun]): Array[Float] =
    val tails = rows(n * heads, c.rotary)
    cpu.columns(x, n * heads, width, width - c.rotary, c.rotary, tails)
    runs.foreach { run =>
      val span = Span(run.first, run.count, run.cache.position)
      cpu.rope(tails, span, heads, c.rotary, c.frequencies, RopePairing.Adjacent)
    }
    tails

  private def store(layer: Int, w: GlmAttention, kv: Array[Float], n: Int, runs: IndexedSeq[GlmRun]): Unit =
    val latent = rows(n, c.rank)
    cpu.columns(kv, n, c.rowWidth, 0, c.rank, latent)
    cpu.rmsNorm(latent, w.kvNorm, n, c.rank, epsA, latent)
    val tails = rotatedTails(kv, n, heads = 1, c.rowWidth, runs)
    runs.foreach { run =>
      loop(run.count) { i =>
        val row = run.first + i
        val at = row * c.rowWidth
        System.arraycopy(latent, row * c.rank, kv, at, c.rank)
        System.arraycopy(tails, row * c.rotary, kv, at + c.rank, c.rotary)
        run.cache.store(layer, run.cache.length + i, kv, at)
      }
    }

  /** One batch reuses the projection buffers across heads and the scores across queries. */
  private final class Heads(layer: Int, q: Array[Float], n: Int, runs: IndexedSeq[GlmRun]):
    private val tails = rotatedTails(q, n, c.heads, c.keyWidth, runs)
    private val projected = rows(n, c.rank)
    private val mixed = rows(n, c.rank)
    private val scores = new Array[Double](runs.iterator.map(r => r.cache.length + r.count).max)
    private val sums = new Array[Double](c.rank)

    def concatenate(w: GlmAttention): Array[Float] =
      val plain = rows(n, c.plain)
      val values = rows(n, c.value)
      val out = rows(n, outputWidth)
      loop(c.heads) { h =>
        cpu.columns(q, n, queryWidth, h * c.keyWidth, c.plain, plain)
        cpu.matmul(plain, n)(w.keys(h) -> projected)
        runs.foreach { run =>
          loop(run.count)(i => attend(run.cache, h, run.first + i, visible = run.cache.length + i + 1))
        }
        cpu.matmul(mixed, n)(w.values(h) -> values)
        loop(n)(row => System.arraycopy(values, row * c.value, out, (row * c.heads + h) * c.value, c.value))
      }
      out

    private def attend(cache: GlmCache, head: Int, row: Int, visible: Int): Unit =
      val start = row * c.rank
      val tail = (row * c.heads + head) * c.rotary
      @tailrec def score(j: Int, best: Double): Double =
        if j == visible then best
        else
          val page = cache.page(j)
          val at = cache.offset(layer, j)
          val content = dot(projected, start, page, at, c.rank)
          val rotary = dot(tails, tail, page, at + c.rank, c.rotary)
          scores(j) = (content + rotary) * scoreScale
          score(j + 1, Math.max(best, scores(j)))

      val top = score(0, Double.NegativeInfinity)
      Arrays.fill(sums, 0.0)
      val total = sumOf(visible) { j =>
        val weight = Math.exp(scores(j) - top)
        val page = cache.page(j)
        val at = cache.offset(layer, j)
        loop(c.rank)(k => sums(k) += weight * page(at + k))
        weight
      }
      loop(c.rank)(k => mixed(start + k) = (sums(k) / total).toFloat)
