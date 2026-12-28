package scallama.cuda

import scallama.Sizes.aligned
import scallama.backend.MemoryFault
import scala.collection.mutable
import scala.util.{Failure, Success, Try}

/** A model's weights are placed inside a few slabs, each allocated through the arena. The card
  * rounds every allocation up to its 2 MiB pages: a separate block for each weight pays that
  * rounding for every weight, while a slab pays it once. A weight at most `Small` bytes long is
  * placed in a slab. Nothing inside a slab is freed, so the slabs are freed with the arena when
  * the backend is released. A weight that belongs to something that may be given back sooner
  * takes a block of its own (`DeviceMemory.releasable`).
  */
private final class WeightSlabs(arena: DeviceMemory):
  import WeightSlabs.*

  /** One slab. `base` is its first address. `next` is the offset from `base` where the next
    * weight starts, so the space from there to the end of the slab is free.
    */
  private final case class Open(base: DevPtr, next: Long)

  /** The slabs opened so far, in the order they were opened. Nothing inside a slab is ever
    * freed, so the list only grows. It is mutable because the one thread that loads the model
    * adds to it.
    */
  private val slabs = mutable.ArrayBuffer.empty[Open]

  /** Bytes of slab space the card has allocated so far. */
  def reserved: Long = slabs.size * Slab

  /** Bytes of the slabs given to weights so far. */
  def used: Long = slabs.foldLeft(0L)((total, slab) => total + slab.next)

  /** Returns a function that gives the same address for successive uploads. Temporary space
    * belongs to the image pass; permanent space belongs to the model.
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
      val size = aligned(bytes, Alignment)
      bestFit(size) match
        case Some(i) => placed(i, size)
        case None =>
          Try(arena.allocPersistent(Slab)) match
            case Success(base) =>
              slabs += Open(base, 0L)
              placed(slabs.size - 1, size)
            case Failure(e: CudaError) if MemoryFault.allocationFailed(e) => arena.alloc(bytes)
            case Failure(e) => throw e

  /** The slab for the next placement of `size` bytes: among the slabs with room for it, the
    * one with the least room left.
    */
  private def bestFit(size: Long): Option[Int] =
    slabs.indices.filter(i => room(i) >= size).minByOption(i => room(i))

  /** How much room slab `i` has left. */
  private def room(i: Int): Long = Slab - slabs(i).next

  /** The address where `size` bytes are placed in slab `i`; the slab's next offset moves past
    * them.
    */
  private def placed(i: Int, size: Long): DevPtr =
    val slab = slabs(i)
    val at = slab.base + slab.next
    slabs.update(i, Open(slab.base, slab.next + size))
    at

private object WeightSlabs:
  /** The largest weight placed inside a slab. A longer weight takes a block of its own from the
    * arena.
    */
  private[cuda] val Small = 32L << 20

  /** The size of a slab. The driver rounds allocations up to its 2 MiB pages, so a separate
    * block for one weight wastes part of a page. A slab pays that once for all weights placed
    * inside it.
    */
  private[cuda] val Slab = 128L << 20

  /** The most bytes that matrices of `bytes` together can take, together with the small
    * weights of the same model part: whole slabs, plus one more slab for those small weights
    * and for the space the matrices leave unused at the end of a slab.
    */
  private[cuda] def atMost(bytes: Long): Long = aligned(bytes, Slab) + Slab

  /** Every placement starts at a multiple of this many bytes. Kernels read blocks that are not
    * aligned in aligned words, so a weight has to start at such a place.
    */
  private[cuda] val Alignment = 256L
