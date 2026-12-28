package scallama.cuda

import scallama.backend.MemoryFault
import scala.collection.mutable
import scala.util.{Failure, Success, Try}

/** Weight space of a model is sub-allocated from a few slabs, each one allocated through the
  * arena: the card rounds an allocation up to its 2 MiB pages, and per-weight blocks pay that
  * for every weight while a slab pays it once. A weight at most `Small` long is placed in a
  * slab; nothing inside a slab is freed, so the slabs go with the arena when the backend is
  * released. A weight of something that may be given back sooner takes a block of its own
  * (`DeviceMemory.releasable`).
  */
private final class WeightSlabs(arena: DeviceMemory):
  import WeightSlabs.*

  /** A slab: `base` is its first address and `next` the offset from it where the next weight
    * of it starts, so the space before that is the slab's free tail.
    */
  private final case class Open(base: DevPtr, next: Long)

  /** The slabs open so far, in the order they were opened. Nothing inside one is given back,
    * so the list only grows; mutable because the one thread that loads the model adds to it.
   */
  private val slabs = mutable.ArrayBuffer.empty[Open]

  /** Bytes of slabs the card has as far as they were allocated. */
  def reserved: Long = slabs.size * Slab

  /** Bytes of the slabs given to weights so far. */
  def used: Long = slabs.foldLeft(0L)((total, slab) => total + slab.next)

  /** The same address for successive uploads. Temporary space belongs
    * to the image pass, permanent space to the model.
    */
  def staging(bytes: Long, temporary: Boolean): () => DevPtr =
    if temporary then
      val buffer = arena.scratch()
      () => buffer(bytes)
    else
      val ptr = place(bytes)
      () => ptr

  /** Where a weight of `bytes` starts. */
  def place(bytes: Long): DevPtr =
    require(!arena.released, "weight placement after backend release")
    if bytes > Small || arena.separate then arena.alloc(bytes)
    else
      val size = aligned(bytes)
      bestFit(size) match
        case Some(i) => placed(i, size)
        case None =>
          Try(arena.allocPersistent(Slab)) match
            case Success(base) =>
              slabs += Open(base, 0L)
              placed(slabs.size - 1, size)
            case Failure(e: CudaError) if MemoryFault.allocationFailed(e) => arena.alloc(bytes)
            case Failure(e) => throw e

  /** The slab the next placement of `size` goes into: the one with the least room left among
    * those that have room for it.
   */
  private def bestFit(size: Long): Option[Int] =
    slabs.indices.filter(i => room(i) >= size).minByOption(i => room(i))

  /** How much room slab `i` has left. */
  private def room(i: Int): Long = Slab - slabs(i).next

  /** The address of the placement of `size` in slab `i`, which takes it. */
  private def placed(i: Int, size: Long): DevPtr =
    val slab = slabs(i)
    val at = slab.base + slab.next
    slabs.update(i, Open(slab.base, slab.next + size))
    at

  /** `bytes` as a placement is placed: rounded up to the alignment a kernel reads. */
  private def aligned(bytes: Long): Long = (bytes + Alignment - 1) / Alignment * Alignment

private object WeightSlabs:
  /** The largest weight that is sub-allocated; one longer takes a block of the arena of its
    * own.
    */
  private[cuda] val Small = 32L << 20

  /** Slab size. The driver rounds allocations up to its 2 MiB pages, so a block of one weight
    * wastes part of a page of it; a slab pays that once while it is sub-allocated.
   */
  private[cuda] val Slab = 128L << 20

  /** Bytes that matrices of `bytes` together take at most, with the small weights of the same model part:
    * whole slabs, and one more for those and for what the matrices leave empty at the end of a slab.
    */
  private[cuda] def atMost(bytes: Long): Long = ExpertCache.rounded(bytes, Slab) + Slab

  /** What a kernel reads unaligned words of: every placement starts at a multiple of this. */
  private[cuda] val Alignment = 256L
