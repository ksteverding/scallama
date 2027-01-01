package scallama.backend

import java.util.Arrays
import java.util.concurrent.{ArrayBlockingQueue, ForkJoinPool}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}
import scallama.Sizes
import scallama.{VectorModule, loop, softmax}
import scala.annotation.tailrec

/** Keeps the transposed inputs of at most one product for reuse. Concurrent calls get separate
  * buffers, and a call that finishes after close cannot return its buffer to the backend.
  */
private[backend] final class CpuBatch(heap: HeapMemory = HeapMemory.live):
  import CpuBatch.*
  private val spare = new AtomicReference(Option(new ArrayBlockingQueue[Array[Columns]](1)))

  def close(): Unit = spare.set(None)

  def multiply(x: Array[Float], n: Int, weight: CpuBackend.Matrix, out: Array[Float]): Unit =
    val rows = weight.rows
    val dim = weight.cols
    val width = lanes(n, dim)
    val w = weight.data
    def scalar(): Unit =
      CpuBackend.parallel(rows)(r => loop(n)(t => out(t * rows + r) = CpuBackend.dot(w, r * dim, x, t * dim, dim)))
    if width == 1 then scalar()
    else
      val groups = Math.ceilDiv(n, width)
      // When there are few input rows, divide the weight rows too.
      val parts = Math.ceilDiv(4 * workers, groups).min((rows / width).max(1))
      val blocks = Blocks(groups * parts)
      def boundary(p: Int) = (p.toLong * rows / parts).toInt
      val pool = spare.get()
      // Decoder products also come through here. When growing the transpose would exceed the
      // free heap budget, keep the scalar path available without requesting a garbage
      // collection.
      val buffers = pool.flatMap(q => Option(q.poll()))
        .filter(c => c.length >= blocks.jobs && c.head.capacity >= dim)
        .orElse(Option.when(columnBytes(width, dim) * blocks.jobs <= heap.headroom)(Array.fill(blocks.jobs)(Columns(dim, width))))
      buffers match
        case None => scalar()
        case Some(columns) =>
          CpuBackend.parallel(blocks.jobs) { thread =>
            blocks(thread) { task =>
              val t = task / parts * width
              val part = task % parts
              val first = boundary(part)
              columns(thread)(dim, x, t * dim, dim, width.min(n - t), w, first * dim, dim, boundary(part + 1) - first) { (i, r, dot) =>
                out((t + i) * rows + first + r) = dot
              }
            }
          }
          pool.foreach(q => q.offer(columns): Unit)

/** Products of a batch of float rows with a common matrix. During encoder attention, that
  * matrix contains the keys of one head.
  */
private[scallama] object CpuBatch:
  private val vector = VectorModule.present
  private val workers = 2 * ForkJoinPool.getCommonPoolParallelism

  // Let a worker claim another block as soon as it finishes this one.
  private final class Blocks(tasks: Int):
    val jobs = tasks.min(workers)
    private val next = AtomicInteger(jobs)
    // The JIT compiles the scheduling loop separately from the arithmetic. A long request can
    // give a worker extra jobs after its first, whereas the warm-up had one job per worker.
    def apply(first: Int)(body: Int => Unit): Unit =
      @tailrec def run(i: Int): Unit =
        body(i)
        if jobs < tasks then
          val j = next.getAndIncrement()
          if j < tasks then run(j)
      run(first)

  // Spread long runs of independent activation functions across workers. Leave enough values
  // per task to amortize the cost of a parallel stream.
  inline def activate(n: Int)(inline body: Int => Unit): Unit =
    val chunk = 4096
    if n < 4 * chunk then loop(n)(body)
    else CpuBackend.parallel(Math.ceilDiv(n, chunk)) { task =>
      val from = task * chunk
      loop(from, from + chunk.min(n - from), 1)(body)
    }

  private def lanes(n: Int, dim: Int): Int =
    if dim % 4 == 0 && vector && n >= BatchVectors.lanes then BatchVectors.lanes else 1

  private final class Columns(val capacity: Int, width: Int):
    private val inputs = new Array[Float](Sizes.elements(capacity, width))
    private val dots = new Array[Float](Sizes.elements(2, width))

    /** Transposes a few queries once. A partial group can ignore the unused vector lanes. For
      * an odd number of rows, the last row is read twice.
      */
    inline def apply(dim: Int, x: Array[Float], from: Int, pitch: Int, n: Int,
        w: Array[Float], start: Int, stride: Int, rows: Int)(inline save: (Int, Int, Float) => Unit): Unit =
      loop(0, n, width) { base =>
        val count = width.min(n - base)
        loop(count)(i => loop(dim)(d => inputs(d * width + i) = x(from + (base + i) * pitch + d)))
        loop(0, rows, 2) { r =>
          val first = start + r * stride
          val second = if r + 1 < rows then first + stride else first
          BatchVectors.pair(inputs, w, first, second, dim, dots)
          loop(count) { i =>
            save(base + i, r, dots(i))
            if r + 1 < rows then save(base + i, r + 1, dots(i + width))
          }
        }
      }

  private final class Attention(n: Int, heads: Int, dim: Int):
    val width = lanes(n, dim)
    val block = n.min(16)
    val paired = width > 1 && BatchVectors.mixes(dim)
    val keys = if paired then n.min(64) else 1
    val tasks = Math.ceilDiv(n, block) * heads

  private def columnBytes(width: Int, cols: Int): Long =
    if width > 1 then 4L * width * (cols + 2L) else 0L

  /** A retained batch of input columns can coexist with live attention jobs. A single span
    * bounds any packed group of this size.
    */
  def scratchBytes(n: Int, heads: Int, dim: Int, hidden: Int): Long =
    if n == 0 then 0L
    else
      val retained = columnBytes(lanes(n, dim), dim).max(columnBytes(lanes(n, hidden), hidden))
      val head = dim / heads
      val a = Attention(n, heads, head)
      val sums = 8L * a.block * (n + head.toLong)
      val values = 8L * a.keys * head
      retained * workers + (columnBytes(a.width, head) + sums + values) * a.tasks.min(workers)

  def attend(q: Array[Float], k: Array[Float], v: Array[Float], span: Span, heads: Int, dim: Int, scale: Float, out: Array[Float]): Unit =
    val n = span.n
    val pitch = heads * dim
    val shape = Attention(n, heads, dim)
    import shape.*
    val blocks = Blocks(tasks)
    CpuBackend.parallel(blocks.jobs) { thread =>
      val columns = Option.when(width > 1)(Columns(dim, width))
      val scores = Array.ofDim[Double](block, n)
      val mixed = Array.ofDim[Double](block, dim)
      val values = new Array[Double](Sizes.elements(dim, keys))
      blocks(thread) { task =>
        val t = task / heads * block
        val count = block.min(n - t)
        val start = span.row0 * pitch + task % heads * dim
        val at = start + t * pitch
        def record(i: Int, j: Int, dot: Float): Unit =
          val score = if dot.isFinite then dot.toDouble else scallama.dot(q, at + i * pitch, k, start + j * pitch, dim)
          scores(i)(j) = score * scale
        columns match
          case Some(tile) => tile(dim, q, at, pitch, count, k, start, pitch, n)(record)
          case None =>
            loop(n) { j =>
              loop(count)(i => record(i, j, CpuBackend.dot(q, at + i * pitch, k, start + j * pitch, dim)))
            }
        loop(count) { i =>
          softmax(scores(i))
          Arrays.fill(mixed(i), 0.0)
        }
        // Convert a block of strided values once for all queries.
        loop(0, n, keys) { j =>
          val rows = keys.min(n - j)
          loop(rows) { r =>
            val row = start + (j + r) * pitch
            loop(dim)(d => values(r * dim + d) = v(row + d))
          }
          if paired then
            loop(0, count, 2) { i =>
              val other = (i + 1).min(count - 1)
              BatchVectors.mix(values, dim, j, rows, scores(i), scores(other), mixed(i), mixed(other))
            }
          else loop(count) { i =>
            val sum = mixed(i)
            val weight = scores(i)(j)
            loop(dim)(d => sum(d) += weight * values(d))
          }
        }
        loop(count)(i => loop(dim)(d => out(at + i * pitch + d) = mixed(i)(d).toFloat))
      }
    }
