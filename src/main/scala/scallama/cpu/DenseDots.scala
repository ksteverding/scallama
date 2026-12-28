package scallama.cpu

import scallama.gguf.{GgmlType, TensorInfo}
import jdk.incubator.vector.FloatVector
import scallama.MulAddLanes

/** A pass that checks drafted tokens can keep up to eight output sums in vector registers
  * while a K-quant is unpacked. Each call consumes one output row and writes one scalar for each
  * token. Separate entry points for each format let HotSpot compile each decoder.
  */
private[cpu] object DenseDots:
  val Rows = 8
  def apply(decoder: ExpertRows, t: TensorInfo, row: Int, x: Array[Float], start: Int, n: Int, out: Array[Float]): Unit =
    t.tpe match
      case GgmlType.Q4_K => four(decoder, t, row, x, start, n, out)
      case GgmlType.Q6_K => six(decoder, t, row, x, start, n, out)
      case GgmlType.Q8_0 => eight(decoder, t, row, x, start, n, out)
      case other => throw IllegalArgumentException(s"no fused multi-row dot for $other")

  private def four(decoder: ExpertRows, t: TensorInfo, row: Int, x: Array[Float], start: Int, n: Int, out: Array[Float]): Unit =
    accumulate(4, decoder, t, row, x, start, n, out)
  private def six(decoder: ExpertRows, t: TensorInfo, row: Int, x: Array[Float], start: Int, n: Int, out: Array[Float]): Unit =
    accumulate(6, decoder, t, row, x, start, n, out)
  private def eight(decoder: ExpertRows, t: TensorInfo, row: Int, x: Array[Float], start: Int, n: Int, out: Array[Float]): Unit =
    accumulate(8, decoder, t, row, x, start, n, out)

  private inline def accumulate(inline bits: Int, decoder: ExpertRows, t: TensorInfo, row: Int, x: Array[Float], start: Int, n: Int, out: Array[Float]): Unit =
    val cols = t.cols
    val stride = t.rows
    val floats = ExpertRows.floats
    var a = FloatVector.zero(floats)
    var b = a
    var c = a
    var d = a
    var e = a
    var f = a
    var g = a
    var h = a
    val in = start * cols
    decoder.vectors(bits, t, row) { (offset, weight) =>
      val i = in + offset
      a = MulAddLanes(weight, FloatVector.fromArray(floats, x, i), a)
      b = MulAddLanes(weight, FloatVector.fromArray(floats, x, cols + i), b)
      if n > 2 then c = MulAddLanes(weight, FloatVector.fromArray(floats, x, 2 * cols + i), c)
      if n > 3 then d = MulAddLanes(weight, FloatVector.fromArray(floats, x, 3 * cols + i), d)
      if n > 4 then e = MulAddLanes(weight, FloatVector.fromArray(floats, x, 4 * cols + i), e)
      if n > 5 then f = MulAddLanes(weight, FloatVector.fromArray(floats, x, 5 * cols + i), f)
      if n > 6 then g = MulAddLanes(weight, FloatVector.fromArray(floats, x, 6 * cols + i), g)
      if n > 7 then h = MulAddLanes(weight, FloatVector.fromArray(floats, x, 7 * cols + i), h)
    }
    val dst = start * stride + row
    out(dst) = ExpertRows.total(a)
    out(stride + dst) = ExpertRows.total(b)
    if n > 2 then out(2 * stride + dst) = ExpertRows.total(c)
    if n > 3 then out(3 * stride + dst) = ExpertRows.total(d)
    if n > 4 then out(4 * stride + dst) = ExpertRows.total(e)
    if n > 5 then out(5 * stride + dst) = ExpertRows.total(f)
    if n > 6 then out(6 * stride + dst) = ExpertRows.total(g)
    if n > 7 then out(7 * stride + dst) = ExpertRows.total(h)
