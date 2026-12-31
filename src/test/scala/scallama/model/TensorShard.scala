package scallama.model

import java.lang.foreign.MemorySegment
import scallama.gguf.TensorInfo

private[model] object TensorShard:
  /** One equal part of a matrix or stack of expert matrices, in the file's own encoding. */
  def slice(t: TensorInfo, axis: Int, rank: Int, size: Int): TensorInfo =
    val dims = t.shape
    require((dims.length == 2 || dims.length == 3) && dims.forall(_ > 0), s"expected a matrix or expert matrices, got $t")
    require(dims.indices.contains(axis), s"$t has no axis $axis")
    require(size > 0 && rank >= 0 && rank < size, s"rank $rank outside a group of $size")
    require(dims(axis) % size == 0, s"axis $axis of $t cannot be divided equally among $size ranks")
    val shape = IArray.tabulate(dims.length)(i => if i == axis then dims(i) / size else dims(i))
    val block = t.tpe.blockElems
    require(t.cols % block == 0 && shape.last % block == 0, s"$t needs whole blocks of $block in every source and shard row")
    require(t.data.byteSize() == t.tpe.byteSize(t.elems), s"$t has the wrong number of bytes")
    val factors = t.factors.map { values =>
      require(values.length == 1 || (dims.length == 3 && values.length == dims(0)), s"$t needs one factor or one per expert")
      if axis == 0 && values.length > 1 then values.slice(rank * shape(0), (rank + 1) * shape(0)) else values
    }

    // Each combination of indices before the split axis contributes one contiguous part.
    // Heap storage lets the CPU workers read the parts after the source mapping closes.
    val data = MemorySegment.ofArray(new Array[Byte](Math.toIntExact(t.data.byteSize() / size)))
    val groups = dims.take(axis).product
    val bytes = data.byteSize() / groups
    for i <- 0 until groups do
      MemorySegment.copy(t.data, (i.toLong * size + rank) * bytes, data, i * bytes, bytes)
    t.copy(shape = shape, data = data, factors = factors)
