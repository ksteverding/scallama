package scallama.cpu

import scallama.{argMax, loop, sumOf}
import scallama.gguf.{GgmlType, TensorInfo}

/** Q8 uses one activation scale for every 256 columns. Q8Per32 uses the GPU's positive
  * scale for every 32 columns. Float32 keeps the precision of the reference feed-forward
  * network.
  */
enum ExpertArithmetic(private[cpu] val groupSize: Int):
  case Float32 extends ExpertArithmetic(0)
  case Q8 extends ExpertArithmetic(256)
  case Q8Per32 extends ExpertArithmetic(32)

private[cpu] trait QuantizedInput:
  def pack(x: Array[Float], at: Int): Unit
  def dot(tensor: TensorInfo, row: Long, worker: Int): Float

private[cpu] object QuantizedInput:
  def supported(t: TensorInfo): Boolean = t.tpe == GgmlType.Q4_K || t.tpe == GgmlType.Q6_K

  // When two extremes tie, the block representation takes the sign of the first one.
  // Always overwrite the sums of a group of zeros, because this workspace is reused for the next token.
  inline def pack(x: Array[Float], at: Int, cols: Int, groupSize: Int)(
      inline scale: (Int, Float) => Unit, inline value: (Int, Int) => Unit,
      inline sum: (Int, Int) => Unit): Unit =
    loop(Math.ceilDiv(cols, groupSize)) { group =>
      val begin = group * groupSize
      val base = at + begin
      val count = groupSize.min(cols - begin)
      val index = argMax(count)(i => Math.abs(x(base + i)))
      val largest = x(base + index)
      val peak = if groupSize == 32 then Math.abs(largest) else -largest
      val inverse = if peak == 0 then 0f else 127f / peak
      val d = if inverse == 0 then 0f else if groupSize == 32 || inverse.isInfinite then peak / 127f else 1f / inverse
      scale(group, d)
      loop(count / 16) { part =>
        val start = begin + part * 16
        val total = sumOf(16) { i =>
          val v = x(at + start + i)
          // The reciprocal can overflow on finite subnormal inputs.
          val scaled = if inverse.isInfinite then v.toDouble * 127.0 / peak else (inverse * v).toDouble
          val q = Math.rint(scaled).toInt.max(-127).min(127)
          value(start + i, q)
          q.toDouble
        }
        sum(start / 16, total.toInt)
      }
    }
