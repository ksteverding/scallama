package scallama.backend

import scala.annotation.tailrec
import scallama.Sizes
import scallama.{argMax, loop, sumOf, MulAdd, VectorModule}
import scallama.backend.CpuBackend.{Kv, Matrix}
import java.util.Arrays
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.atomic.AtomicReference

/** A backend keeps one `Wave` for reuse across caller threads. Concurrent passes borrow
  * separate waves, and a pass that finishes after close can only return its wave to its
  * detached queue.
  */
private[backend] final class CpuAttention:
  import CpuAttention.*
  private val spare = new AtomicReference(Option(new ArrayBlockingQueue[Wave](1)))

  def close(): Unit = spare.set(None)

  def apply(q: Array[Float], cache: Kv, layer: Int, span: Span, heads: Int, kvHeads: Int,
      dim: Int, scale: Float, window: Int, out: Array[Float], sinks: Option[Matrix], cap: Option[Float]): Unit =
    checkHeadGroups(heads, kvHeads)
    checkCapacity(cache, layer, span, window)
    for pool <- cache.pool if pool.pooled(layer) do
      require(span.pos0 >= pool.until, s"queries of a pooled layer lie behind its pool, from row ${pool.until}")
    if span.n > 0 then
      val pool = spare.get()
      val wave = pool.flatMap(queue => Option(queue.poll())).getOrElse(new Wave)
      Pass(q, cache, layer, span, heads, kvHeads, dim, scale, window, out, sinks, cap, wave).run()
      pool.foreach(queue => queue.offer(wave): Unit)

/** Queries that share a KV head reuse its keys and values in the L2 cache. Key blocks start
  * at absolute multiples of the page size, even for rings and windows, so that the arithmetic
  * stays repeatable.
  */
private[scallama] object CpuAttention:
  private val Keys = KvPages.BlockSize
  // Each head occupies one float element of the 256-bit vector in AttentionVectors.singleScores.
  private[backend] inline val Heads = 8
  private val Queries = 256
  private val vector = VectorModule.present

  private[backend] def checkHeadGroups(heads: Int, kvHeads: Int): Unit =
    require(heads > 0 && kvHeads > 0 && heads % kvHeads == 0, "attention requires whole KV head groups")

  private[backend] def checkCapacity(cache: Kv, layer: Int, span: Span, window: Int): Unit =
    if cache.layout.compact && span.n > 0 then
      val needed = span.untilKey(span.n - 1, window).toLong - span.firstKey(0, window)
      val capacity = cache.layout.layers(layer).capacity
      require(needed <= capacity, s"attention span needs $needed cached rows, layer $layer holds $capacity")

  private final class Scratch(val dim: Int):
    val keys = new Array[Float](Sizes.elements(Keys, dim)) // transposed, consecutive positions in SIMD lanes
    val values = new Array[Float](Sizes.elements(Keys, dim))
    val queryColumns = new Array[Float](Sizes.elements(Heads, dim))
    val interleaved = new Array[Float](Sizes.elements(Keys, Heads))
    val decoded = new Array[Float](dim)
    val scores = new Array[Float](Sizes.elements(Heads, Keys))
    val precise = new Array[Double](Sizes.elements(Heads, Keys))
    val lostWeight = new Array[Boolean](Heads)
    val mixed = new Array[Float](Sizes.elements(Heads, dim))
    val rescale = new Array[Double](Heads)

  // Consecutive sets of four pages go to four independent reductions in rotation. This gives
  // a long single request more jobs than it has KV heads. The part that a key belongs to
  // depends only on its position, so a prompt combines the very same sums.
  private val Pages = 4
  private val Parts = 4
  private val workers = Runtime.getRuntime.availableProcessors()

  /** Splits the disjoint rows of one streamed text run among workers. Each worker normalizes,
    * rotates and stores its own rows before the caller hands the cache to attention on the GPU.
    */
  def prepareRows(span: Span)(store: Span => Unit): Unit =
    val jobs = workers.min(span.n)
    // A retry records ring overwrites in a scoped map on the calling thread. Parallel streams
    // do not inherit that binding.
    if jobs <= 1 || KvWrites.tracking then store(span)
    else
      def boundary(job: Int): Int = (job.toLong * span.n / jobs).toInt
      CpuBackend.parallel(jobs) { job =>
        val from = boundary(job)
        store(span.copy(row0 = span.row0 + from, n = boundary(job + 1) - from, pos0 = span.pos0 + from))
      }

  private final class Wave:
    val states = Array.fill(Sizes.elements(workers, Parts))(new Partial(0, 0))
    private val staging = Array.fill[Option[Scratch]](workers)(None)

    def jobs(n: Int, dim: Int)(body: (Int, Scratch) => Unit): Unit =
      CpuBackend.parallel(workers.min(n)) { slot =>
        val s = staging(slot).filter(_.dim >= dim).getOrElse {
          val larger = new Scratch(dim)
          staging(slot) = Some(larger)
          larger
        }
        loop(slot, n, workers)(job => body(job, s))
      }

  /** The peak size in bytes of the primitive arrays across the layers of a model. The
    * scheduler holds at most four partial summaries per worker, independent of the context
    * length.
    */
  def scratchBytes(dim: Int, heads: Int, batch: Int): Long =
    val queries = Queries.min(batch.min(Queries) * heads.min(Heads))
    val staging = 4L * ((2 * Keys + 2 * Heads + 1) * dim.toLong + 2 * Heads * Keys) + 8L * Heads * Keys + 9L * Heads
    workers * (staging + Parts * queries * (17L + 8L * dim))

  private final class Partial(val queries: Int, val elements: Int):
    val top = new Array[Double](queries)
    val mass = new Array[Double](queries)
    val numerator = new Array[Double](elements)
    val needsRecovery = new Array[Boolean](queries)

    def clear(start: Int, end: Int, dim: Int): Unit =
      Arrays.fill(top, start, end, Double.NegativeInfinity)
      Arrays.fill(mass, start, end, 0.0)
      Arrays.fill(numerator, start * dim, end * dim, 0.0)
      Arrays.fill(needsRecovery, start, end, false)

  private final case class Tile(kv: Int, head: Int, count: Int, first: Int, rows: Int, recoverAt: Option[Int] = None):
    def queries = count * rows

  private final class Pass(q: Array[Float], cache: Kv, layer: Int, span: Span, heads: Int, kvHeads: Int,
      dim: Int, scale: Float, window: Int, out: Array[Float], sinks: Option[Matrix], cap: Option[Float],
      workspace: Wave):
    private val states = workspace.states
    private val group = heads / kvHeads
    private val groups = Math.ceilDiv(group, Heads)
    private val rows = Queries / Heads.min(group)
    private val parts = Parts.min(Math.ceilDiv(span.untilKey(span.n - 1, window), Pages * Keys)).max(1)

    private def geometry(t: Int): Tile =
      val kv = t / groups % kvHeads
      val h = t % groups * Heads
      val first = t / groups / kvHeads * rows
      Tile(kv, kv * group + h, Heads.min(group - h), first, rows.min(span.n - first))

    def run(): Unit =
      val tiles = Math.ceilDiv(span.n, rows) * kvHeads * groups
      loop(0, tiles, workers) { wave =>
        val n = workers.min(tiles - wave)
        workspace.jobs(n * parts, dim) { (job, s) =>
          reducePart(geometry(wave + job / parts), s, job)
        }
        workspace.jobs(n, dim) { (job, s) =>
          finish(geometry(wave + job), s, job * parts)
        }
      }

    private def reducePart(t: Tile, s: Scratch, job: Int): Unit =
      if states(job).queries < t.queries || states(job).elements < t.queries * dim then
        states(job) = new Partial(t.queries, t.queries * dim)
      val state = states(job)
      state.clear(0, t.queries, dim)
      tile(t, s, state, job % parts)

    private def finish(t: Tile, s: Scratch, start: Int): Unit =
      loop(t.rows) { r =>
        loop(t.count) { h =>
          val i = r * t.count + h
          if any(0, parts)(p => states(start + p).needsRecovery(i)) then
            val row = Tile(t.kv, t.head + h, count = 1, first = t.first + r, rows = 1, recoverAt = Some(i))
            loop(parts) { p =>
              val state = states(start + p)
              state.clear(i, i + 1, dim)
              tile(row, s, state, p)
            }
          val at = ((span.row0 + t.first + r) * heads + t.head + h) * dim
          val sink = sinks match
            case Some(matrix) => matrix.data(t.head + h)
            case None         => Float.NegativeInfinity
          combine(states, start, parts, i, dim, sink, s.rescale, out, at)
        }
      }

    private def tile(t: Tile, s: Scratch, state: Partial, part: Int): Unit =
      val from = span.firstKey(t.first, window)
      val until = span.untilKey(t.first + t.rows - 1, window)
      val single = t.rows == 1 && t.count == Heads && vector && AttentionVectors.eightHeads
      if single then
        val at = ((span.row0 + t.first) * heads + t.head) * dim
        loop(dim)(d => loop(t.count)(h => s.queryColumns(d * Heads + h) = q(at + h * dim + d)))
      val firstPage = from / Keys
      val lastPage = Math.ceilDiv(until, Keys)
      val firstSet = firstPage / Pages
      val begin = firstSet + Math.floorMod(part - firstSet, Parts)
      loop(begin, Math.ceilDiv(lastPage, Pages), Parts) { set =>
        loop((set * Pages).max(firstPage), ((set + 1) * Pages).min(lastPage), 1) { page =>
          val base = page * Keys
          val low = (from - base).max(0)
          val high = (until - base).min(Keys)
          pack(cache, layer, t.kv * dim, dim, base, low, high, s, single)
          if single then AttentionVectors.singleScores(s.keys, dim, s.queryColumns, low, high, s.interleaved, s.scores)
          attend(t, base, low, high, s, state, single)
        }
      }

    private def attend(t: Tile, base: Int, low: Int, high: Int, s: Scratch, state: Partial, single: Boolean): Unit =
      loop(t.rows) { r =>
        val first = span.firstKey(t.first + r, window)
        val until = span.untilKey(t.first + r, window)
        val start = (first - base).max(low)
        val end = (until - base).min(high)
        if start < end then
          val query = ((span.row0 + t.first + r) * heads + t.head) * dim
          val i = t.recoverAt.getOrElse(r * t.count)
          val fullUncapped = cap.isEmpty && start == 0 && end == Keys
          if !single && t.recoverAt.isEmpty then product(q, query, dim, s.keys, Keys, 0, dim, Keys, t.count, s.scores, 0)
          loop(t.count) { h =>
            val at = h * Keys
            val wide = t.recoverAt.isDefined || any(start, end)(j => !(s.scores(at + j) * scale).isFinite)
            // Other pages may already have contributed float scores in any partition.
            if wide && t.recoverAt.isEmpty && end - start < until - first then state.needsRecovery(i + h) = true
            val best =
              if wide then wideMaximum(s, at, start, end, scale, cap) { j =>
                overflowDot(dim) { d =>
                  val key = if single then j * dim + d else d * Keys + j
                  q(query + h * dim + d).toDouble * s.keys(key)
                }
              }
              else if fullUncapped && vector then AttentionVectors.maximum(s.scores, at, Keys, scale).toDouble
              else maximum(s.scores, at, start, end, scale, cap).toDouble
            weights(s, state, i + h, h, start, end, best, fullUncapped, wide)
          }
          accumulate(s, state, i, t.count, start, end, fullUncapped)
      }

    private def accumulate(s: Scratch, state: Partial, i: Int, count: Int, start: Int, end: Int, fullUncapped: Boolean): Unit =
      if fullUncapped then product(s.scores, 0, Keys, s.values, dim, 0, Keys, dim, count, s.mixed, 0)
      loop(count) { h =>
        val off = (i + h) * dim
        val factor = s.rescale(h)
        loop(dim) { d =>
          val column = h * dim + d
          val partial =
            if !fullUncapped || !s.mixed(column).isFinite then sumOf(end - start) { j =>
              s.precise(h * Keys + start + j) * s.values((start + j) * dim + d)
            }
            else if s.lostWeight(h) then
              val mixed = s.mixed(column).toDouble
              val missing = sumOf(end - start) { j =>
                val at = h * Keys + start + j
                if s.scores(at) == 0f then s.precise(at) * s.values((start + j) * dim + d) else 0.0
              }
              mixed + missing
            else s.mixed(column).toDouble
          state.numerator(off + d) = state.numerator(off + d) * factor + partial
        }
      }

  private inline def any(start: Int, end: Int)(inline test: Int => Boolean): Boolean =
    @tailrec def check(i: Int): Boolean =
      if i >= end then false
      else if test(i) then true
      else check(i + 1)
    check(start)

  private def combine(states: Array[Partial], start: Int, parts: Int, i: Int, dim: Int, sink: Float,
      factors: Array[Double], out: Array[Float], at: Int): Unit =
    @tailrec def maximum(p: Int, best: Double): Double =
      if p == parts then best
      else maximum(p + 1, Math.max(best, states(start + p).top(i)))
    val top = maximum(0, sink.toDouble)
    val real = sumOf(parts) { p =>
      val state = states(start + p)
      factors(p) = mass(state.top(i), top)
      factors(p) * state.mass(i)
    }
    val total = real + (if sink == Float.NegativeInfinity then 0.0 else mass(sink, top))
    loop(dim) { d =>
      val weighted = sumOf(parts)(p => factors(p) * states(start + p).numerator(i * dim + d))
      out(at + d) = (weighted / total).toFloat
    }

  /** Load only the union of the visible rows. A logical block can straddle a ring seam. */
  private def pack(cache: Kv, layer: Int, col: Int, dim: Int, base: Int, low: Int, high: Int, s: Scratch, single: Boolean): Unit =
    val storage = cache.layout.layers(layer)
    val stride = KvCacheType.q8RowBytes(storage.width).toInt
    val span = Span(0, high - low, base + low)
    CpuPagedKv.pieces(cache, storage, span) { (block, skip, slot, n) =>
      block.packed match
        case None =>
          val k = block.k(layer)
          val v = block.v(layer)
          loop(n) { j =>
            val pos = low + skip + j
            val at = (slot + j) * storage.width + col
            if single then System.arraycopy(k, at, s.keys, pos * dim, dim)
            else loop(dim)(d => s.keys(d * Keys + pos) = k(at + d))
            System.arraycopy(v, at, s.values, pos * dim, dim)
          }
        case Some(packed) =>
          val k = packed.k(layer)
          val v = packed.v(layer)
          loop(n) { j =>
            val pos = low + skip + j
            val at = (slot + j) * stride
            if single then decode(k, at, col, dim, s.keys, pos * dim)
            else
              decode(k, at, col, dim, s.decoded, 0)
              loop(dim)(d => s.keys(d * Keys + pos) = s.decoded(d))
            decode(v, at, col, dim, s.values, pos * dim)
          }
    }

  private def decode(data: Array[Byte], at: Int, col: Int, dim: Int, dest: Array[Float], start: Int): Unit =
    if vector then AttentionVectors.decodeHead(data, at, col, dim, dest, start)
    else CpuQ8Kv.decodeHead(data, at, col, dim, dest, start)

  private def mass(score: Double, top: Double): Double =
    if score == top then 1.0 else Math.exp(score - top)

  private def weights(s: Scratch, state: Partial, i: Int, h: Int, start: Int, end: Int,
      best: Double, fullUncapped: Boolean, wide: Boolean): Unit =
    val at = h * Keys
    val top = Math.max(state.top(i), best)
    val factor = mass(state.top(i), top)
    s.lostWeight(h) = false
    def keep(j: Int, weight: Double): Double =
      s.precise(j) = weight
      // A subnormal FP32 weight can lose most of its significant bits even when multiplying it
      // by a large value would bring it back into the normal range.
      if fullUncapped && s.scores(j) < java.lang.Float.MIN_NORMAL && weight > 0.0 then
        s.scores(j) = 0f
        s.lostWeight(h) = true
      weight

    def pageMass(): Double =
      System.arraycopy(s.scores, at, s.interleaved, at, Keys)
      if vector then AttentionVectors.weights(s.scores, at, Keys, top.toFloat)
      else loop(Keys)(j => s.scores(at + j) = AttentionExp(s.scores(at + j) - top.toFloat))
      def pageWeight(j: Int): Double =
        val weight = s.scores(j)
        keep(j, if weight < java.lang.Float.MIN_NORMAL then mass(s.interleaved(j), top) else weight.toDouble)
      // Four adjacent weights per term shorten the dependency chain on a full page.
      sumOf(Keys / 4) { group =>
        val j = at + 4 * group
        val left = pageWeight(j) + pageWeight(j + 1)
        val right = pageWeight(j + 2) + pageWeight(j + 3)
        left + right
      }

    def preciseMass(): Double =
      sumOf(end - start) { j =>
        val pos = at + start + j
        val weight = mass(if wide then s.precise(pos) else s.scores(pos).toDouble, top)
        s.scores(pos) = weight.toFloat
        keep(pos, weight)
      }

    val more =
      if fullUncapped && !wide && top.isFinite && top == top.toFloat.toDouble then pageMass()
      else preciseMass()
    s.rescale(h) = factor
    state.mass(i) = state.mass(i) * factor + more
    state.top(i) = top

  // Each finite float product fits exactly in a double. The sum is rounded only once, so
  // changing the order of the terms cannot break a tie when a scaled float score overflows.
  private inline def overflowDot(dim: Int)(inline product: Int => Double): Double =
    @tailrec def add(d: Int, finite: java.math.BigDecimal, other: Double): Double =
      if d >= dim then finite.doubleValue() + other
      else
        val term = product(d)
        if term.isFinite then add(d + 1, finite.add(new java.math.BigDecimal(term)), other)
        else add(d + 1, finite, other + term)
    add(0, java.math.BigDecimal.ZERO, 0.0)

  private def wideMaximum(s: Scratch, at: Int, start: Int, end: Int, scale: Float, cap: Option[Float])(wideDot: Int => Double): Double =
    (start until end).foldLeft(Double.NegativeInfinity) { (best, j) =>
      val score = wideDot(j) * scale
      val capped = cap.fold(score)(bound => (bound * Math.tanh(score / bound)).toFloat.toDouble)
      s.precise(at + j) = capped
      Math.max(best, capped)
    }

  private def maximum(scores: Array[Float], at: Int, start: Int, end: Int, scale: Float, cap: Option[Float]): Float =
    loop(start, end, 1)(j => scores(at + j) *= scale)
    cap.foreach { bound =>
      loop(start, end, 1)(j => scores(at + j) = (bound * Math.tanh(scores(at + j).toDouble / bound)).toFloat)
    }
    val best = argMax(end - start)(j => scores(at + start + j))
    scores(at + start + best)

  private def product(a: Array[Float], at: Int, pitch: Int, b: Array[Float], stride: Int, bt: Int,
      inner: Int, cols: Int, rows: Int, dest: Array[Float], offset: Int): Unit =
    if vector then AttentionVectors.product(a, at, pitch, b, stride, bt, inner, cols, rows, dest, offset)
    else scalar(a, at, pitch, b, stride, bt, inner, cols, rows, dest, offset)

  private[backend] def scalar(a: Array[Float], at: Int, pitch: Int, b: Array[Float], stride: Int, bt: Int,
      inner: Int, cols: Int, rows: Int, dest: Array[Float], offset: Int): Unit =
    loop(rows) { r =>
      val start = offset + r * cols
      Arrays.fill(dest, start, start + cols, 0f)
      loop(inner) { k =>
        val x = a(at + r * pitch + k)
        loop(cols)(c => dest(start + c) = MulAdd(x, b(bt + k * stride + c), dest(start + c)))
      }
    }
