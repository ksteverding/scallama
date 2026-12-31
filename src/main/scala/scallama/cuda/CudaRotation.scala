package scallama.cuda

import scallama.backend.{KvCacheType, Rotation, Span}

private[cuda] final class CudaRotation(driver: DeviceBlocks, arena: DeviceMemory, axisPlaces: DeviceMemory#Scratch):
  /** The positions uploaded last and where they are stored: the calls of one pass share an array. */
  private final class Uploaded(val at: Array[Int], val block: DeviceMemory.Allocation)
  private var uploadedPlaces = Option.empty[Uploaded]

  private def devicePlaces(at: Array[Int]): DevPtr =
    val block = axisPlaces.allocation(at.length * 4L)
    if !uploadedPlaces.exists(previous => (block eq previous.block) && (at eq previous.at)) then
      uploadedPlaces = None
      driver.upload(block.ptr, at)
      uploadedPlaces = Some(Uploaded(at, block))
    block.ptr

  /** What the kernels that rotate head vectors take: the frequencies, how the pairs are laid
    * out, and the positions on several axes with the axis of each pair, or nulls for plain positions.
    */
  final case class DeviceRotation(frequencies: DevPtr, lead: Int, at: DevPtr, axes: DevPtr)

  def apply(rotation: Rotation, span: Span, headDim: Int): DeviceRotation =
    val pairs = headDim / 2
    require(rotation.frequencies.length >= pairs, "too few rotary frequencies for the head dimension")
    val (at, axes) = rotation.positions.fold((DevPtr.Null, DevPtr.Null)) { p =>
      require(p.at.length >= 3L * span.n && p.axes.length >= pairs, "positions do not match the span")
      require(p.axes.iterator.take(pairs).forall(_ < 3), "rotary axis exceeds the three position words of a row")
      (devicePlaces(p.at), arena.table(p.axes))
    }
    DeviceRotation(arena.table(rotation.frequencies), rotation.pairing.splitPairs(headDim).getOrElse(-1), at, axes)

  /** Rotates the head vectors of `span` in `x` with the kernel for heads of any width. */
  def rotateHeads(rope: Driver#Kernel, x: DevPtr, span: Span, heads: Int, headDim: Int, rotation: Rotation): Unit =
    val r = this(rotation, span, headDim)
    rope.launch(Kernels.blocks(span.n.toLong * heads * (headDim / 2), 256), 1, 256)(
      x.floats(span.row0.toLong * heads * headDim), r.frequencies, span.n, heads, headDim, span.pos0, r.lead, r.at, r.axes)

private[cuda] object CudaRotation:
  import Kernels.{Warp, blocks}

  /** Threads of a block that handles one head vector: one per rotary pair, in whole warps. */
  def headThreads(headDim: Int): Int = blocks(headDim / 2, Warp) * Warp
  // The fused kernels read and write one rotary pair per thread.
  def fusedHeads(dim: Int): Boolean = dim % 2 == 0 && dim <= KvCacheType.MaxPreparedWidth
