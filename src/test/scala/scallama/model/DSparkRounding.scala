package scallama.model

import scallama.backend.{Activation, CpuBackend, ExpertRouting, Routing, Span}
import scallama.gguf.Dequant
import scallama.model.inkling2.Inkling2Ops
import scala.collection.mutable.ArrayBuffer

/** Isolate operand rounding on the tiny Inkling target. Round its cache to half in both
  * runs. With `roundProducts`, also round both inputs of dense and expert products for
  * batches of nine or more, keeping the router in float (Products, GroupedExperts).
  * The sums still run on the processor, so this does not predict the last bits on a card.
  */
private[model] final class DSparkRounding(roundProducts: Boolean) extends CpuBackend:
  // LoopPassChecks runs every visit of a piece before moving to the next piece.
  private val routed = ArrayBuffer.empty[Vector[Set[Int]]]

  def choices(visit: Int, visits: Int): Vector[Set[Int]] =
    routed.grouped(visits).flatMap(_(visit)).toVector

  private def half(row: Buf): Buf = row.map(x => java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(x)))

  override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
    super.kvStore(cache, layer, span, half(k), half(v))

  override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
    if roundProducts && n >= 9 then
      val rows = half(x)
      for (w, y) <- products do super.matmul(rows, n)(CpuBackend.Matrix(half(w.data), w.rows, w.cols) -> y)
    else super.matmul(x, n)(products*)

  override def expertFfn(x: Buf, n: Int, router: Weight, experts: Experts, used: Int,
      activation: Activation, routing: ExpertRouting, out: Buf): Unit =
    val scores = new Array[Float](n * experts.count)
    super.matmul(x, n)(router -> scores)
    val picks = Routing.select(scores, n, experts.count, used, routing, experts.choice)
    routed += picks.experts.grouped(used).map(_.toSet).toVector
    if !roundProducts || n < 9 then super.expertFfn(x, n, router, experts, used, activation, routing, out)
    else
      import experts.{dim, hidden}
      val gu   = half(Dequant.all(experts.gate))
      val down = half(Dequant.all(experts.down))
      java.util.Arrays.fill(out, 0, dim * n, 0f)
      for t <- 0 until n do
        val input = half(x.slice(t * dim, (t + 1) * dim))
        for i <- t * used until (t + 1) * used do
          val e = picks.experts(i)
          val gateUp = Inkling2Ops.matvec(gu, dim, 2 * hidden, input, e * 2 * hidden * dim)
          val act = half(Array.tabulate(hidden)(j => activation.gated(gateUp(j), gateUp(j + hidden))))
          val projected = Inkling2Ops.matvec(down, hidden, dim, act, e * dim * hidden)
          for j <- 0 until dim do out(t * dim + j) += picks.weights(i) * projected(j)
