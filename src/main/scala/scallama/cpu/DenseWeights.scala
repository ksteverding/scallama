package scallama.cpu

import ExpertPacking.{Q4Bytes, Q6Bytes}
import java.lang.foreign.{Arena, MemorySegment}
import java.util.concurrent.atomic.AtomicLong
import jdk.incubator.vector.{FloatVector, ShortVector, VectorOperators as Op}
import scala.annotation.tailrec
import scala.util.Using
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.loop

/** Optional host copy of weights for integer products. The GGUF mapping remains the source
  * for DMA and for matrices in their original format. Every worker writes a range of complete
  * blocks that no other worker writes.
  */
private[scallama] object DenseWeights:
  private[cpu] final class NoRoom(cause: OutOfMemoryError) extends RuntimeException(cause)
  def eligible(t: TensorInfo): Boolean = QuantizedInput.supported(t) && t.cols % 256 == 0
  def bytes(ts: Seq[TensorInfo]): Long =
    ts.iterator.filter(eligible).map(t => t.elems / 256 * ExpertPacking.stride(t.tpe)).sum

  private[cpu] def prepare(ts: Seq[TensorInfo], arena: Arena, workers: Int, releaseMapped: Boolean = false): Map[TensorInfo, TensorInfo] =
    Using.resource(ExpertTeam(workers)) { team =>
      ts.distinct.filter(eligible).map { t =>
        val blocks = t.elems / 256
        val stride = ExpertPacking.stride(t.tpe)
        val next = AtomicLong()
        val claim = Math.ceilDiv(blocks, 8L * workers).max(1)
        val data = try arena.allocate(blocks * stride, 64)
          catch case error: OutOfMemoryError => throw NoRoom(error)
        team.run { _ =>
          @tailrec def fill(): Unit =
            val first = next.getAndAdd(claim)
            if first < blocks then
              val count = claim.min(blocks - first)
              ExpertPacking.blocks(t, first, count, data.asSlice(first * stride, count * stride))
              fill()
          fill()
        }
        if releaseMapped && t.data.isMapped then t.data.unload()
        t -> t.copy(data = data)
      }.toMap
    }

/** The transposed integer activation is shared by all output rows. There is one primitive
  * block method per format, so the JIT can compile its SIMD operations independently.
  */
private[cpu] final class DensePackedRow(cols: Int) extends QuantizedInput:
  private val input = Q8LaneRow(cols, 256)
  export input.pack
  private val blocks = input.blocks

  /** The loop over a row and its running sum are in one method (`four`, `six`). HotSpot
    * keeps a vector in a register across iterations only when it is a local that the method
    * itself made. If it is passed in as an argument, it is an object, written to the heap
    * and read back at every block.
    */
  def dot(t: TensorInfo, row: Long, worker: Int): Float =
    if t.tpe == GgmlType.Q4_K then four(t.data, row) else six(t.data, row)

  // One method per format: HotSpot's optimizing compiler cannot handle both loops in one method.
  private def four(data: MemorySegment, row: Long): Float =
    val n = blocks.length
    val x = input.storage
    val block = blocks(0)
    val w = data.asSlice(row * n * Q4Bytes, n.toLong * Q4Bytes)
    var sum = FloatVector.zero(FloatVector.SPECIES_256)
    loop(n)(i => sum = block.block4(w, i.toLong * Q4Bytes, x, i.toLong * LaneBlock.Bytes, sum))
    LaneBlock.total(sum)

  private def six(data: MemorySegment, row: Long): Float =
    val n = blocks.length
    val x = input.storage
    val block = blocks(0)
    val w = data.asSlice(row * n * Q6Bytes, n.toLong * Q6Bytes)
    var sum = FloatVector.zero(FloatVector.SPECIES_256)
    loop(n)(i => sum = block.block6(w, i.toLong * Q6Bytes, x, i.toLong * LaneBlock.Bytes, sum))
    LaneBlock.total(sum)

private[cpu] object DensePackedRow:
  import LaneBlock.*

  /** Apply the four nibbles of each weight lane to four input rows.
    * Each short sums 16 terms, with a magnitude of at most 16 * 15 * 127 = 30,480.
    * Widen and scale in the same order as a prepared single-row product. Keep the
    * eight accumulators local so HotSpot can leave them in registers.
    *
    * The part of a block that all four inputs share is read once. Written out for each
    * input, it was more than HotSpot's first compiler can handle ("out of virtual registers").
    * If HotSpot gives up on a method after a first compile without a profile, the method
    * never reaches the optimizing compiler, and every vector is an object.
    */
  def fourInputs(t: TensorInfo, row: Int, inputs: Array[DensePackedRow], i: Int, start: Int, out: Array[Float]): Unit =
    val blocks = t.cols / 256
    val base = row.toLong * blocks * Q4Bytes
    val dst = start * t.rows + row
    val in0 = inputs(i).input.storage
    var sum0 = FloatVector.zero(floats)
    val in1 = inputs(i + 1).input.storage
    var sum1 = FloatVector.zero(floats)
    val in2 = inputs(i + 2).input.storage
    var sum2 = FloatVector.zero(floats)
    val in3 = inputs(i + 3).input.storage
    var sum3 = FloatVector.zero(floats)
    loop(blocks) { k =>
      val w = t.data.asSlice(base + k.toLong * Q4Bytes, Q4Bytes)
      val x0 = in0.asSlice(k.toLong * Bytes, Bytes)
      var p0 = ShortVector.zero(shorts)
      val x1 = in1.asSlice(k.toLong * Bytes, Bytes)
      var p1 = ShortVector.zero(shorts)
      val x2 = in2.asSlice(k.toLong * Bytes, Bytes)
      var p2 = ShortVector.zero(shorts)
      val x3 = in3.asSlice(k.toLong * Bytes, Bytes)
      var p3 = ShortVector.zero(shorts)
      loop(4) { group =>
        var packed = load(w, group * 32).reinterpretAsInts()
        loop(4) { part =>
          val q = packed.reinterpretAsShorts().and(15.toShort)
          val at = group * 128 + part * 32
          p0 = p0.add(q.mul(load(x0, at)))
          p1 = p1.add(q.mul(load(x1, at)))
          p2 = p2.add(q.mul(load(x2, at)))
          p3 = p3.add(q.mul(load(x3, at)))
          packed = packed.lanewise(Op.LSHR, 4)
        }
      }
      val scales = scaleBytes(w, 128)
      val minimums = scaleBytes(w, 136)
      val d = Dequant.half(w)(144)
      val dmin = Dequant.half(w)(146)
      sum0 = accumulate4(x0, scaled4(scales, p0), minimums, d, dmin, sum0)
      sum1 = accumulate4(x1, scaled4(scales, p1), minimums, d, dmin, sum1)
      sum2 = accumulate4(x2, scaled4(scales, p2), minimums, d, dmin, sum2)
      sum3 = accumulate4(x3, scaled4(scales, p3), minimums, d, dmin, sum3)
    }
    out(i * t.rows + dst) = total(sum0)
    out((i + 1) * t.rows + dst) = total(sum1)
    out((i + 2) * t.rows + dst) = total(sum2)
    out((i + 3) * t.rows + dst) = total(sum3)
