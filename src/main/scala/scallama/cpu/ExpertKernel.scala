package scallama.cpu

import java.util.function.IntConsumer
import java.util.concurrent.atomic.AtomicLong
import scala.annotation.tailrec
import scallama.backend.{Activation, Routes}
import scallama.backend.CpuBackend.ExpertSet
import scallama.loop
import java.util.Arrays

/** A reusable workspace for layers with the given shape. The router has already normalized
  * the routes. A caller may pass only the CPU subset; zero weights are also legal. All memory
  * segments must be accessible to platform threads and stay alive through the call.
  */
final class ExpertKernel private[cpu](shape: ExpertSet, private[scallama] val maxRows: Int, private[cpu] val maxUsed: Int,
    threads: Int, vectorized: Boolean, makeInput: Option[Int => QuantizedInput], preparedGroup: Int) extends AutoCloseable:
  def this(shape: ExpertSet, maxRows: Int, maxUsed: Int, threads: Int = Runtime.getRuntime.availableProcessors(),
      vectorized: Boolean = true, arithmetic: ExpertArithmetic = ExpertArithmetic.Float32) =
    this(shape, maxRows, maxUsed, threads, vectorized,
      Option.when(arithmetic.groupSize > 0)(cols => if ExpertTrial.mx(shape) then MxBlock.Input(cols, arithmetic.groupSize) else Q8VectorRow(cols, arithmetic.groupSize)), arithmetic.groupSize)

  private val dim = shape.dim
  private val hidden = shape.hidden
  require(maxRows > 0 && maxUsed > 0 && dim > 0 && hidden > 0 && shape.count > 0 && threads > 0)
  private val capacity = Math.multiplyExact(maxRows, maxUsed)
  private val inner = new Array[Float](Math.multiplyExact(capacity, hidden))
  private val result = new Array[Float](Math.multiplyExact(capacity, dim))

  // Each expert heads a linked list of routing slots. Only experts with rows get work.
  private val head = new Array[Int](shape.count)
  private val next = new Array[Int](capacity)
  private val experts = new Array[Int](shape.count)
  private var groups = 0
  private val rowOf = new Array[Int](capacity) // the input row of each slot
  private var set = shape
  private var input = Array.emptyFloatArray
  private var activation = Activation.Silu
  private val scratch = Array.fill(threads)(ExpertRows(dim.max(hidden), vectorized))

  // A worker that finishes early takes another range. Each claim covers 32 independent
  // output accumulators, so the cost of claiming is spread over them, and the cursor resets
  // between products.
  private val cursor = AtomicLong()
  private inline def distribute(rows: Int)(inline visit: (Int, Int, Int) => Unit): Unit =
    val chunk = 32
    val perExpert = (rows - 1) / chunk + 1
    @tailrec def claim(): Unit =
      val job = cursor.getAndIncrement()
      if job < groups.toLong * perExpert then
        val begin = (job % perExpert).toInt * chunk
        visit(experts((job / perExpert).toInt), begin, begin + chunk.min(rows - begin))
        claim()
    claim()

  private inline def uses(e: Int)(inline visit: Int => Unit): Unit =
    var slot = head(e)
    while slot >= 0 do
      visit(slot)
      slot = next(slot)

  private def squaredRelu(x: Float): Float =
    if set.uncapped then ExpertSet.squaredRelu(x)
    else
      val positive = 16f * Math.tanh(Math.max(0f, x) / 16f).toFloat
      positive * positive

  // Repeated uses share each decoded row of the one input matrix.
  private def upRows(row: ExpertRows, e: Int, begin: Int, end: Int): Unit =
    val first = head(e)
    loop(begin, end, 1) { j =>
      val index = set.upRow(e, j)
      if next(first) < 0 then
        inner(first * hidden + j) = squaredRelu(row.single(set.up, index, dim, input, rowOf(first) * dim))
      else
        row.read(set.up, index, dim)
        uses(e)(s => inner(s * hidden + j) = squaredRelu(row.dot(input, rowOf(s) * dim, dim)))
    }

  private def gateRows(row: ExpertRows, e: Int, begin: Int, end: Int): Unit =
    loop(begin, end, 1) { j =>
      val gb = set.bias.fold(0f)(_.gate.data(e * hidden + j))
      val ub = set.bias.fold(0f)(_.up.data(e * hidden + j))
      val first = head(e)
      if next(first) < 0 then
        val at = rowOf(first) * dim
        val gate = row.single(set.gate, set.gateRow(e, j), dim, input, at)
        inner(first * hidden + j) = activation.gated(gate + gb, row.single(set.up, set.upRow(e, j), dim, input, at) + ub)
      else
        row.read(set.gate, set.gateRow(e, j), dim)
        uses(e)(s => inner(s * hidden + j) = activation(row.dot(input, rowOf(s) * dim, dim) + gb))
        row.read(set.up, set.upRow(e, j), dim)
        uses(e)(s => inner(s * hidden + j) *= activation.linearInput(row.dot(input, rowOf(s) * dim, dim) + ub))
    }

  private def downRows(row: ExpertRows, e: Int, begin: Int, end: Int): Unit =
    loop(begin, end, 1) { j =>
      val index = e.toLong * dim + j
      val bias = set.bias.fold(0f)(_.down.data(e * dim + j))
      val first = head(e)
      if next(first) < 0 then result(first * dim + j) = row.single(set.down, index, hidden, inner, first * hidden) + bias
      else
        row.read(set.down, index, hidden)
        uses(e)(s => result(s * dim + j) = row.dot(inner, s * hidden, hidden) + bias)
    }

  // Both precisions use the same ranges, barriers and complete-expert jobs. A down
  // input can be packed only after all of its gated elements have been published.
  private trait Products:
    def gates(w: Int, e: Int, begin: Int, end: Int): Unit
    def downs(w: Int, e: Int, begin: Int, end: Int): Unit
    def prepareDown(e: Int): Unit = ()
    private val gateUp: IntConsumer = w => distribute(hidden)((e, begin, end) => gates(w, e, begin, end))
    private val down: IntConsumer = w => distribute(dim)((e, begin, end) => downs(w, e, begin, end))
    private val whole: IntConsumer = w =>
      val perWorker = groups / threads
      loop(w * perWorker, (w + 1) * perWorker, 1) { g =>
        val e = experts(g)
        gates(w, e, 0, hidden)
        prepareDown(e)
        downs(w, e, 0, dim)
      }

    def run(rows: Int): Unit =
      if rows == 1 && groups % threads == 0 && (threads == 1 || groups > threads) then team.run(whole)
      else
        cursor.set(0)
        team.run(gateUp)
        loop(groups)(g => prepareDown(experts(g)))
        cursor.set(0)
        team.run(down)

  private object Floating extends Products:
    def gates(w: Int, e: Int, begin: Int, end: Int): Unit =
      if set.ungated then upRows(scratch(w), e, begin, end) else gateRows(scratch(w), e, begin, end)
    def downs(w: Int, e: Int, begin: Int, end: Int): Unit = downRows(scratch(w), e, begin, end)

  private final class Packed(make: Int => QuantizedInput) extends Products:
    val inputs = Array.fill(maxRows)(make(dim))
    private val gated = Array.fill(capacity)(make(hidden))

    def gates(w: Int, e: Int, begin: Int, end: Int): Unit = uses(e) { slot =>
      val x = inputs(rowOf(slot))
      if set.ungated then
        loop(begin, end, 1)(j => inner(slot * hidden + j) = squaredRelu(x.dot(set.up, set.upRow(e, j), w)))
      else loop(begin, end, 1) { j =>
        val gb = set.bias.fold(0f)(_.gate.data(e * hidden + j))
        val ub = set.bias.fold(0f)(_.up.data(e * hidden + j))
        inner(slot * hidden + j) = activation.gated(x.dot(set.gate, set.gateRow(e, j), w) + gb, x.dot(set.up, set.upRow(e, j), w) + ub)
      }
    }

    def downs(w: Int, e: Int, begin: Int, end: Int): Unit = uses(e) { slot =>
      loop(begin, end, 1)(j => result(slot * dim + j) = gated(slot).dot(set.down, e.toLong * dim + j, w) + set.bias.fold(0f)(_.down.data(e * dim + j)))
    }

    override def prepareDown(e: Int): Unit = uses(e)(s => gated(s).pack(inner, s * hidden))

  private lazy val packed =
    if !vectorized || !ExpertTrial.canQuantize(shape) then None
    else makeInput.map(Packed(_))
  private def packedFor(weights: ExpertSet): Option[Packed] =
    packed.filter(_ => ExpertTrial.canQuantize(weights) && ExpertTrial.mx(weights) == ExpertTrial.mx(shape))
  private lazy val prepared = Packed(Q8LaneRow(_, preparedGroup))
  private val one = Routes(new Array[Int](1), new Array[Float](1))
  private val team = ExpertTeam(threads)

  /** Adds one expert's contribution to a single row. */
  def add(weights: ExpertSet, e: Int, weight: Float, x: Array[Float], act: Activation, out: Array[Float]): Unit = synchronized {
    one.experts(0) = e
    one.weights(0) = weight
    layer(weights, x, 1, one, act, out)
  }

  def add(weights: PreparedExperts, e: Int, weight: Float, x: Array[Float], act: Activation, out: Array[Float]): Unit = synchronized {
    one.experts(0) = e
    one.weights(0) = weight
    layer(weights, x, 1, one, act, out)
  }

  def layer(weights: PreparedExperts, x: Array[Float], rows: Int, picks: Routes, act: Activation, out: Array[Float]): Unit =
    weights.packed match
      case Some(w) if vectorized && preparedGroup != 0 && !ExpertTrial.mx(shape) =>
        run(w, x, rows, picks, act, out, Some(prepared))
      case _ => layer(weights.original, x, rows, picks, act, out)

  /** Adds the weighted expert mix to `out` in routing order. Inputs and outputs are flat,
    * row-major arrays and may be the same array. Each row has `picks.experts.length / rows` slots.
    */
  def layer(weights: ExpertSet, x: Array[Float], rows: Int, picks: Routes, act: Activation, out: Array[Float]): Unit =
    run(weights, x, rows, picks, act, out, packedFor(weights))

  /** The same for rows that have different numbers of slots: slot `s` belongs to row `row(s)`. */
  def slots(weights: ExpertSet, x: Array[Float], rows: Int, picks: Routes, row: Array[Int], act: Activation, out: Array[Float]): Unit =
    run(weights, x, rows, picks, row, act, out, packedFor(weights))

  /** The device applies the routing weights after it has interleaved the two sets of products. */
  private[cpu] def products(weights: ExpertSet, x: Array[Float], rows: Int, ids: Array[Int], row: Array[Int], out: Array[Float], at: Int): Unit = synchronized {
    require(weights.ungated && at >= 0 && at + ids.length.toLong * dim <= out.length)
    evaluate(weights, x, rows, ids, row, Activation.Linear, packedFor(weights))
    System.arraycopy(result, 0, out, at, ids.length * dim)
  }

  private def run(weights: ExpertSet, x: Array[Float], rows: Int, picks: Routes, act: Activation, out: Array[Float],
      products: Option[Packed]): Unit =
    val used = picks.experts.length / rows
    require(picks.experts.length % rows == 0 && used <= maxUsed)
    run(weights, x, rows, picks, Array.tabulate(picks.experts.length)(_ / used), act, out, products)

  private def run(weights: ExpertSet, x: Array[Float], rows: Int, picks: Routes, row: Array[Int], act: Activation, out: Array[Float],
      products: Option[Packed]): Unit = synchronized {
    require(picks.experts.length == picks.weights.length && out.length >= rows.toLong * dim)
    evaluate(weights, x, rows, picks.experts, row, act, products)
    loop(picks.experts.length) { s =>
      val dest = rowOf(s) * dim
      val weight = picks.weights(s) * weights.scale(picks.experts(s))
      loop(dim)(i => out(dest + i) += weight * result(s * dim + i))
    }
  }

  private def evaluate(weights: ExpertSet, x: Array[Float], rows: Int, ids: Array[Int], row: Array[Int], act: Activation,
      products: Option[Packed]): Unit =
    require(weights.dim == dim && weights.hidden == hidden && weights.count == shape.count)
    require(dim % weights.gate.tpe.blockElems == 0 && dim % weights.up.tpe.blockElems == 0 && hidden % weights.down.tpe.blockElems == 0)
    require(rows > 0 && rows <= maxRows && x.length >= rows.toLong * dim)
    val n = ids.length
    require(n == row.length && n <= capacity)
    input = x
    set = weights
    activation = act
    groups = 0
    Arrays.fill(head, -1)
    loop(n) { s =>
      val e = ids(s)
      require(e >= 0 && e < head.length && row(s) >= 0 && row(s) < rows)
      rowOf(s) = row(s)
      if head(e) < 0 then
        experts(groups) = e
        groups += 1
      next(s) = head(e)
      head(e) = s
    }
    if n > 0 then
      products match
        case Some(p) =>
          loop(rows)(r => p.inputs(r).pack(x, r * dim))
          p.run(rows)
        case None => Floating.run(rows)

  def close(): Unit = synchronized(team.close())
