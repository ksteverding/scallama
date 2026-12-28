package scallama.cpu

import scallama.median
import java.lang.foreign.Arena
import java.util.concurrent.atomic.AtomicInteger
import scala.annotation.tailrec
import scala.collection.mutable
import scallama.backend.Activation
import scallama.gguf.{GgmlType, TensorInfo}
import scallama.loop

/** Workers claim different output rows, so no two workers write the same row. Each
  * worker has scratch to decode one row and reuse it for all activations. A prepared
  * verification can also compute independent integer dot products while the same weight
  * row is cached. Decode keeps the chosen arithmetic at every width. A repeatable pass
  * uses the same float reduction, including for a single row.
  */
final class DenseProducts(width: Int, workers: Int, arithmetic: ExpertArithmetic, repeatable: Boolean = false,
    fused: Set[Int] = DenseProducts.bursts, integers: Set[Int] = Set.empty,
    @scala.annotation.unroll layout: DenseProducts.Layout = DenseProducts.Layout()) extends AutoCloseable:
  import layout.{chunk, weights as prepared}
  require(width > 0 && workers > 0 && chunk > 0 && layout.tile > 0)
  private val rows = Array.fill(workers)(ExpertRows(width, vectorized = true, fixedReduction = true))
  private val direct = mutable.Map.empty[Int, Q8VectorRow]
  private val packed = mutable.Map.empty[Int, DensePackedRow]
  private val bursts = mutable.Map.empty[Int, Array[DenseQ8]]
  private val lanes = mutable.Map.empty[Int, Array[DensePackedRow]]
  private val integerDots = Array.fill(workers)(DenseInteger())
  private val team = ExpertTeam(workers)
  /** Every output element is independent. The feed-forward activation uses the existing
    * product workers only where the cost of dispatching to them pays for itself.
    */
  def gated(gate: Array[Float], up: Array[Float], elems: Int, a: Activation, parallel: Boolean): Unit =
    def part(from: Int, end: Int): Unit = loop(from, end, 1)(i => gate(i) = a.gated(gate(i), up(i)))
    if parallel then team.run(i => part((elems.toLong * i / workers).toInt, (elems.toLong * (i + 1) / workers).toInt))
    else part(0, elems)

  def activationFrom(width: Int, a: Activation, observe: (Int, Long, Long) => Unit = (_, _, _) => ()): Int =
    Seq(1, DenseTrial.Burst, DenseTrial.Batch).map(_ * width).find { n =>
      val input = Array.tabulate(n)(i => (i % 257 - 128) / 32f)
      val gate = input.clone()
      def elapsed(parallel: Boolean) =
        System.arraycopy(input, 0, gate, 0, n)
        val start = System.nanoTime()
        gated(gate, input, n, a, parallel)
        System.nanoTime() - start
      // Alternate their order, warming the worker entry point before recording.
      (0 until 16).foreach(i => elapsed(i % 2 == 0))
      val pairs = (0 until 9).map { i =>
        if i % 2 == 0 then elapsed(false) -> elapsed(true)
        else
          val threaded = elapsed(true)
          elapsed(false) -> threaded
      }
      val serial = pairs.map(_._1).median
      val threaded = pairs.map(_._2).median
      observe(n, serial, threaded)
      threaded < serial
    }.getOrElse(Int.MaxValue)

  def apply(t: TensorInfo, x: Array[Float], n: Int, out: Array[Float]): Unit =
    multiply(t, x, n, out, DenseProducts.serving)

  private[cpu] def multiply(t: TensorInfo, x: Array[Float], n: Int, out: Array[Float], running: () => Boolean): Unit =
    val (cols, outputs) = (t.cols, t.rows)
    require(n > 0 && cols <= width && cols % t.tpe.blockElems == 0)
    require(x.length >= n.toLong * cols && out.length >= n.toLong * outputs)
    // A tile owns its rows of the result. Only an in-place call needs a snapshot,
    // because an expanded output can overwrite the next tile.
    val input = if x eq out then java.util.Arrays.copyOf(x, n * cols) else x
    def tile(start: Int, count: Int): Unit =
      if count == 1 && !repeatable then singleton(t, input, start, out)
      else product(t, input, start, count, out, running)
    if n <= layout.tile then tile(0, n)
    else
      @tailrec def run(start: Int): Unit =
        if start < n && running() then
          val count = layout.tile.min(n - start)
          tile(start, count)
          run(start + count)
      run(0)

  private def product(t: TensorInfo, x: Array[Float], start: Int, n: Int, out: Array[Float], running: () => Boolean): Unit =
    val (cols, outputs) = (t.cols, t.rows)
    val stored = prepared.get(t).filter(_ => arithmetic == ExpertArithmetic.Q8)
    val batch = Option.when(!repeatable && n >= 2 && n <= DenseDots.Rows && integers(n) && cols % 256 == 0 && QuantizedInput.supported(t)) {
      val inputs = bursts.getOrElseUpdate(cols, Array.fill(DenseDots.Rows)(DenseQ8(cols)))
      loop(n)(i => inputs(i).pack(x, (start + i) * cols))
      inputs
    }
    // A core that finishes early takes another chunk. Each claim owns complete rows.
    val few = !repeatable && fused.contains(n) && rows.head.fuses(t)
    // On AVX-512 the width trial repeatedly makes HotSpot deoptimize the fused K decoders.
    // So each input uses the compiled single-row dot product on the same cached weight row.
    val singleDots = few && DenseProducts.avx512 && DenseWeights.eligible(t)
    val stripes = Option.when(!repeatable && layout.widths(n) && stored.nonEmpty) {
      val inputs = lanes.getOrElseUpdate(cols, Array.fill(layout.widths.max)(DensePackedRow(cols)))
      loop(n)(i => inputs(i).pack(x, (start + i) * cols))
      inputs
    }
    val weight = stored.getOrElse(t)
    claims(outputs, running()) { (w, first, end) =>
      val row = rows(w)
      if stripes.nonEmpty then
        val inputs = stripes.get
        val groups = if t.tpe == GgmlType.Q4_K then n - n % 4 else 0
        loop(first, end, 1) { r =>
          loop(0, groups, 4)(i => DensePackedRow.fourInputs(weight, r, inputs, i, start, out))
          loop(groups, n, 1)(i => out((start + i) * outputs + r) = inputs(i).dot(weight, r, w))
        }
      else if batch.nonEmpty then loop(first, end, 1)(r => integerDots(w)(t, r, batch.get, start, n, out))
      else if singleDots then loop(first, end, 1)(r => loop(n)(i => out((start + i) * outputs + r) = row.single(t, r, cols, x, (start + i) * cols)))
      else if few then loop(first, end, 1)(r => DenseDots(row, t, r, x, start, n, out))
      else DenseProducts.shared(first, end, n)(r => row.read(t, r, cols)) { (r, i) =>
        out((start + i) * outputs + r) = row.dot(x, (start + i) * cols, cols)
      }
    }

  // Keep separate concrete call sites for the dot products. Changing the layout during
  // the trial must not invalidate the compiled inner loop of a candidate that already warmed up.
  private def singleton(t: TensorInfo, x: Array[Float], start: Int, out: Array[Float]): Unit =
    val cols = t.cols
    val in = start * cols
    val at = start * t.rows
    if arithmetic.groupSize > 0 && DenseWeights.eligible(t) then prepared.get(t) match
      case Some(weight) =>
        val input = packed.getOrElseUpdate(cols, DensePackedRow(cols))
        input.pack(x, in)
        claims(t.rows)((w, a, b) => loop(a, b, 1)(r => out(at + r) = input.dot(weight, r, w)))
      case None =>
        val input = direct.getOrElseUpdate(cols, Q8VectorRow(cols, arithmetic.groupSize))
        input.pack(x, in)
        claims(t.rows)((w, a, b) => loop(a, b, 1)(r => out(at + r) = input.dot(t, r, w)))
    else claims(t.rows)((w, a, b) => loop(a, b, 1)(r => out(at + r) = rows(w).single(t, r, cols, x, in)))

  private inline def claims(outputs: Int, inline running: Boolean = true)(inline run: (Int, Int, Int) => Unit): Unit =
    val next = AtomicInteger()
    team.run { w =>
      @tailrec def claim(): Unit =
        val first = next.getAndAdd(chunk)
        if first < outputs && running then
          run(w, first, first + chunk.min(outputs - first))
          claim()
      claim()
    }

  /** For a test: the activation buffers the caches still hold. */
  private[cpu] def cachedActivationBuffers: Int = synchronized { packed.size + lanes.size }

  def close(): Unit = synchronized {
    try team.close()
    finally
      // The auto arenas of the cached rows become reclaimable once nothing refers to them.
      packed.clear()
      lanes.clear()
      bursts.clear()
      direct.clear()
      layout.arena.filter(_.scope().isAlive).foreach(_.close())
  }

object DenseProducts:
  /** Float products computed directly from a GGUF mapping. For GPT-OSS 20b the vocabulary
    * projection alone would occupy 2.3 GB when expanded on the heap.
    */
  def mapped(tensors: Iterable[TensorInfo], @scala.annotation.unroll minWidth: Int = 1): DenseProducts =
    val width = tensors.iterator.filter(_.shape.length == 2).map(_.cols).foldLeft(minWidth)(_.max(_))
    DenseProducts(width, Runtime.getRuntime.availableProcessors(), ExpertArithmetic.Float32, repeatable = true)

  private val serving = () => true
  private val avx512 = ExpertRows.lanes == 16 && Set("amd64", "x86_64")(sys.props("os.arch"))
  // The worker trial starts with the usual claim size, then times smaller and larger sizes.
  // The starting size is chosen, not measured.
  private[cpu] inline val DefaultChunk = 32

  /** Widths at which several prepared dot products share one cached weight row.
    * Trial workspaces borrow the sample rows. The live team owns the chosen native storage.
    */
  final case class Layout(chunk: Int = DefaultChunk, weights: Map[TensorInfo, TensorInfo] = Map.empty, widths: Set[Int] = Set.empty,
      arena: Option[Arena] = None, tile: Int = Int.MaxValue)
  private[cpu] val bursts = (2 to DenseDots.Rows).toSet
  private[cpu] inline def shared(first: Int, end: Int, n: Int)(inline read: Int => Unit)(inline dot: (Int, Int) => Unit): Unit =
    loop(first, end, 1) { r =>
      read(r)
      loop(n)(i => dot(r, i))
    }
