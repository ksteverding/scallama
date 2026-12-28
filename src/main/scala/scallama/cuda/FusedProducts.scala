package scallama.cuda

import scallama.backend.Activation
import scallama.cuda.Calibration.Route
import scallama.cuda.CudaBackend.{DevWeight, code}
import scallama.cuda.Products.{Product, Quantized}
import scallama.gguf.GgmlType

/** Projections that combine normalization, gating, biases or residual addition with a
  * product. `Products` chooses the route. The fused and separate paths must agree on
  * the input and output widths before the first kernel writes to a caller's buffer.
  */
private final class FusedProducts(products: Products, encoder: Boolean):
  import Kernels.{blocks, MaxGridY, RowsPerBlock, Warp}
  import products.{float16, halfInput, integer, kernels, quantized, route, rowWiseBoth}

  /** Validate the complete list first. A partial list uses a separate kernel per bias. */
  def checkBiases(width: Int, kvWidth: Int, biases: Seq[Option[DevWeight]]): Unit =
    require(biases.indices.forall { i =>
      val expected = if i == 0 then width else kvWidth
      biases(i).forall(b => b.tpe == GgmlType.F32 && b.cols == expected)
    }, "QKV biases must be F32 and match their projections")

  /** The three biased projections have disjoint outputs and all precede rotary embedding. */
  def biasQkv(q: DevPtr, k: DevPtr, v: DevPtr, n: Int, width: Int, kvWidth: Int, biases: Seq[Option[DevWeight]]): Boolean = biases match
    case Seq(Some(qb), Some(kb), Some(vb)) if n == 1 || (encoder && n <= MaxGridY) =>
      kernels.addQkvBias.launch(blocks(width.max(kvWidth), 256), n, 256)(q, k, v, qb.ptr, kb.ptr, vb.ptr, width, kvWidth)
      true
    case _ => false

  private def bf16Row(w: DevWeight): Boolean = w.tpe == GgmlType.BF16 && route(w, 1) == Route.RowWise

  def projectQkv(q: Product, k: Product, v: Product, biases: Seq[Option[DevWeight]])(normalized: => DevPtr): Boolean =
    biases match
      case Seq(Some(qb), Some(kb), Some(vb)) if bf16Row(q._1) && bf16Row(k._1) && bf16Row(v._1) =>
        val (wq, wk, wv) = (q._1, k._1, v._1)
        kernels.bf16QkvBias.launch(blocks(wq.rows + 2L * wk.rows, RowsPerBlock), 1, RowsPerBlock * Warp)(
          wq.ptr, wk.ptr, wv.ptr, normalized, q._2, k._2, v._2, qb.ptr, kb.ptr, vb.ptr, wq.rows, wk.rows, wq.cols)
        true
      case _ => false

  def biasedAdding(x: DevPtr, w: DevWeight, bias: DevWeight, into: DevPtr): Boolean =
    if !bf16Row(w) then false
    else
      kernels.bf16BiasResidual.launch(blocks(w.rows, RowsPerBlock), 1, RowsPerBlock * Warp)(w.ptr, x, bias.ptr, into, w.rows, w.cols)
      true

  /** Normalize directly into the representation needed by the product route. */
  def normalized(x: DevPtr, gain: DevPtr, n: Int, dim: Int, eps: Float, normalized: DevPtr, shares: Int, to: Seq[Product])(fallback: => Unit): Unit =
    require(to.forall((w, _) => w.cols == dim), s"normalized input width $dim must match every projection")
    if n > 0 && dim > 0 && to.nonEmpty then
      val (halved, rest) = to.partition((w, _) => route(w, n).usesHalfInput)
      val packed = if rest.isEmpty then None else integer(n, rest)
      val half = if halved.isEmpty then None else float16(n, halved)
      (packed, half) match
        case (Some(intRun), _) if halved.isEmpty =>
          val input = quantized(n, dim)
          kernels.normQuantize.launch(shares, n, 256)(x, gain, input.values, input.scales, input.sums, dim, eps)
          intRun(input)
        case (_, Some(halfRun)) if rest.isEmpty =>
          val input = halfInput(n, dim)
          kernels.normHalf.launch(shares, n, 256)(x, gain, input, dim, eps)
          halfRun(input)
        case (Some(intRun), Some(halfRun)) =>
          val (input, xHalf) = (quantized(n, dim), halfInput(n, dim))
          kernels.normQuantizeHalf.launch(shares, n, 256)(x, gain, xHalf, input.values, input.scales, input.sums, dim, eps)
          intRun(input)
          halfRun(xHalf)
        case _ => rowWiseBoth(n, to).fold(fallback) { multiply =>
          val input = quantized(n, dim)
          kernels.normQuantizeKeep.launch(if normalized == x then 1 else shares, n, 256)(x, gain, normalized, input.values, input.scales, input.sums, dim, eps)
          multiply(normalized, input)
        }

  /** The same gating prepares the product whether it replaces the output or adds to it. */
  def gated(gate: DevPtr, up: DevPtr, n: Int, dim: Int, activation: Activation)(
      packed: Option[Quantized => Unit], half: => Option[DevPtr => Unit])(fallback: => Unit): Unit =
    packed match
      case Some(multiply) =>
        val input = quantized(n, dim)
        kernels.gatedQuantize.launch(blocks(dim, 256), n, 256)(gate, up, input.values, input.scales, input.sums, dim, activation.code)
        multiply(input)
      case None => half match
        case Some(multiply) =>
          val input = halfInput(n, dim)
          kernels.gatedHalf.launch(blocks(n.toLong * dim, 256), 1, 256)(gate, up, input, n.toLong * dim, activation.code)
          multiply(input)
        case None => fallback
