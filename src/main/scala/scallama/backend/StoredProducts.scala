package scallama.backend

import scallama.Sizes
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.loop
import scallama.model.DeviceNeeds
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.ByteOrder

/** Products of an image encoder with matrices that stay in the format their file stores, where
  * half precision would take a multiple of that space.
  *
  * A block of Q4_1 holds sixteen levels times a scale, plus an offset. The same bits form a
  * block of Q4_0, which the backends read, with eight times the scale added to the offset. The
  * offsets of a row then multiply what the input sums to in each block of 32. That is one
  * product with a matrix of ones and one product with the offsets. So nothing is rounded, and
  * the matrix takes the file's size plus a tenth.
  *
  * @param strip the most rows whose share of the offsets is made at once; this bounds the
  *              buffer
  */
final class StoredProducts[B <: Backend](val backend: B, file: GgufFile, strip: Int = StoredProducts.Strip):
  import backend.{Buf, Weight}
  import StoredProducts.*

  private val weights = WeightLoader[backend.type](backend, file)
  private val offsetted = file.tensors.valuesIterator.filter(t => t.tpe == GgmlType.Q4_1 && t.shape.length == 2).toVector
  private lazy val sums  = backend.alloc(Sizes.elements(strip, offsetted.map(_.cols).max) / Block)
  private lazy val share = backend.alloc(Sizes.elements(strip, offsetted.map(_.rows).max))
  /** For each width of an input, the matrix that sums the input in each block. */
  private lazy val ones = offsetted.map(_.cols).distinct.map { cols =>
    val blocks = cols / Block
    cols -> weights.matrix("ones", IArray(blocks, cols), Array.tabulate(blocks * cols)(i => if i % cols / Block == i / cols then 1f else 0f))
  }.toMap

  /** The product with `t`: it maps an input of a given number of rows to an output. */
  def apply(t: TensorInfo): (Buf, Int, Buf) => Unit = backend match
    case _: CpuBackend => plain(weights.product(t, 0, t.rows))
    case _ if t.tpe == GgmlType.Q4_1 && t.cols % Block == 0 => offset(t)
    case _ if t.tpe.blockElems > 1 && DeviceNeeds.nativeFormats(t.tpe) => plain(backend.weight(t))
    case _ => plain(weights.product(t, 0, t.rows))

  private def plain(w: Weight): (Buf, Int, Buf) => Unit = (in, n, out) => backend.matmul(in, n)(w -> out)

  private def offset(t: TensorInfo): (Buf, Int, Buf) => Unit =
    val parts   = split(t)
    val levels  = backend.weight(parts.levels)
    val offsets = weights.matrix(s"${t.name} offsets", IArray(t.rows, t.cols / Block), parts.offsets)
    val (summing, held, shared) = (ones(t.cols), sums, share)
    (in, n, out) =>
      backend.matmul(in, n)(levels -> out)
      for first <- 0 until n by strip do
        val rows = Math.min(strip, n - first)
        backend.matmul(part(in, first, rows, t.cols), rows)(summing -> held)
        backend.matmul(held, rows)(offsets -> shared)
        backend.add(part(out, first, rows, t.rows), shared, rows * t.rows)

  private def part(x: Buf, first: Int, rows: Int, width: Int): Buf =
    if first == 0 then x
    else backend.within(x, first * width, rows * width).getOrElse(throw UnsupportedOperationException(s"${backend.name} has no part of a buffer"))

object StoredProducts:
  private val Block = GgmlType.Q4_1.blockElems
  private val Strip = 1024
  private val Half  = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)

  private[backend] final case class Parts(levels: TensorInfo, offsets: Array[Float])

  /** A Q4_1 matrix as a Q4_0 matrix with the same levels, plus the offset that each of its
    * blocks adds to them.
    */
  private[backend] def split(t: TensorInfo): Parts =
    val blocks  = Math.toIntExact(t.elems / Block)
    val (from, to) = (t.tpe.blockBytes, GgmlType.Q4_0.blockBytes)
    val data    = Arena.ofAuto().allocate(GgmlType.Q4_0.byteSize(t.elems), 64)
    val offsets = new Array[Float](blocks)
    loop(blocks) { b =>
      val (at, into) = (b.toLong * from, b.toLong * to)
      def half(place: Long) = java.lang.Float.float16ToFloat(t.data.get(Half, place))
      offsets(b) = half(at + 2) + 8 * half(at)
      MemorySegment.copy(t.data, at, data, into, 2)
      MemorySegment.copy(t.data, at + 4, data, into + 2, Block / 2)
    }
    Parts(t.copy(tpe = GgmlType.Q4_0, data = data), offsets)
