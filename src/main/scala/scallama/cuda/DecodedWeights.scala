package scallama.cuda

import scallama.backend.Footprint
import scala.collection.mutable
import scallama.cuda.CudaBackend.DevWeight

/** Weights in the float16 form that the batched products take, kept in device memory that
  * nothing else needs. A quantized weight is decoded for every batch it is multiplied with.
  * A weight kept here is not decoded again.
  *
  * The memory is one block. At the front are the weights that were given a place for good
  * (`pin`): all weights of a small model, and for a larger model those for which it pays
  * most, by what the calibration measured. The rest of the block is written round and round
  * by the other weights. A weight that does not fit behind the last one goes to the
  * beginning of that part, over the weights written there longest ago. So the cache holds
  * the layers used most recently, which is what a long pass needs: a long pass takes its
  * batches through one layer before the next.
  *
  * @param allowed whether the device's spare memory is this cache's to take; asked once
  * @param most    the most memory the cache takes, whatever is spare
  */
private final class DecodedWeights(memory: DeviceMemory, allowed: () => Boolean, most: Long = Long.MaxValue):
  import DecodedWeights.*
  import WeightSlabs.Alignment

  private var reserved = 0L
  private var wanted   = 0L

  /** Reserves `bytes` of device memory so the cache does not take it, for memory that will be
    * allocated later.
    */
  def reserve(bytes: Long): Unit = reserved += bytes

  /** Announces that weights whose decoded forms take `bytes` together will be requested. */
  def expect(bytes: Long): Unit = wanted += bytes + Alignment * (bytes / (1L << 20) + 1)

  /** The cache's memory and its size, once they are decided: at the first use, or when
    * `room` is asked for or `pin` gives places.
    *
    * The size is what the expected weights would take, the most the cache may have, or half of the memory that is free
    * then beyond what is reserved and a margin for scratch. There is no cache if that size is
    * below the minimum, or if the memory cannot be had. The cache gives its memory back for
    * good when the device runs out of memory.
    */
  private var block  = Option.empty[(DevPtr, Long)]
  private var asked  = false

  def heldBytes: Long = block.fold(0L)(_(1))

  def giveBack(): Boolean =
    val previous = block
    block = None
    asked = true
    kept.clear()
    pinned.clear()
    previous.foreach((base, _) => memory.release(base))
    previous.isDefined

  memory.onShortage(() => giveBack())

  /** How much of the weights' decoded form the cache can hold at most, and how much of it
    * there is. Asking for this decides the size of the cache, as a first use does.
    */
  def room: (Long, Long) = (claimed.fold(0L)(_(1)), wanted)

  private def claimed: Option[(DevPtr, Long)] =
    if !asked then
      asked = true
      val size = Seq(wanted, most, (memory.free - reserved - Footprint.ScratchReserve) / 2).min / Alignment * Alignment
      if allowed() && size >= Least then
        block = CudaError.unlessShort(memory.alloc(size) -> size)
    block

  /** The weights with a place for good, in the order of their places, and whether each place
    * has been written; and where each of the other weights is in the part that goes round,
    * with how much of it, in the order in which they were written.
    */
  private val pinned = mutable.LinkedHashMap.empty[DevPtr, Slot]
  private val kept   = mutable.LinkedHashMap.empty[DevPtr, (Long, Long)]
  private var next   = 0L

  /** Where the part of the block that goes round begins. */
  private def round: Long = pinned.lastOption.fold(0L)((_, slot) => slot.at + slot.size)

  private def aligned(bytes: Long): Long = (bytes + Alignment - 1) / Alignment * Alignment

  /** Gives the weights at these addresses, with the bytes of their decoded forms, places for
    * good, in this order and as far as the block has room. This decides the size of the
    * cache, as a first use does.
    */
  def pin(weights: Seq[(DevPtr, Long)]): Unit =
    for (_, size) <- claimed; (ptr, bytes) <- weights if !pinned.contains(ptr) && round + aligned(bytes) <= size do
      pinned(ptr) = Slot(round, aligned(bytes), written = false)
    kept.clear()
    next = round

  /** The bytes of the block that are used for places for good. */
  def forGood: Long = round

  /** Whether the decoded form of the weights at `ptr` is in the cache: in a place for good
    * (written or not: it is written once), or still where it was written last.
    */
  def holds(ptr: DevPtr): Boolean = block.isDefined && (pinned.contains(ptr) || kept.contains(ptr))

  /** Whether a weight can be held, now or later: the cache has memory, or it has not been
    * asked for memory yet. A cache that was refused its memory, or that gave it back, holds
    * nothing from then on. So a "no" here stays "no".
    */
  def mayHold: Boolean = !asked || block.isDefined

  /** Whether `w` can be had as float16 now.
    *
    * It can be had if it is float16 already (not `decoded`), or if its decoded form has or
    * gets a place here (not if it is staged: the address may hold other weights later), or
    * if `scratch` holds it, in which case scratch is taken for the current pass. A product
    * asks this where it chooses its way (`Products.usable`), before anything of it is
    * launched. Without the form, the rows are multiplied by the format's own kernels, which
    * take no memory.
    */
  def affords(w: DevWeight, decoded: Boolean, scratch: DeviceMemory#Scratch): Boolean =
    val bytes = 2L * w.rows * w.cols
    !decoded || DecodedWeights.afforded(!w.staged && places(w.ptr, aligned(bytes)), scratch.atHand, memory.free, bytes)(memory.sparing(scratch(bytes)): Unit)

  /** Whether `place` would find or make a place for a weight whose form takes `room` bytes. The
    * first question decides the size of the cache.
    */
  private def places(ptr: DevPtr, room: Long): Boolean =
    claimed.exists((_, size) => pinned.contains(ptr) || kept.contains(ptr) || (room <= size - round && !(next + room > size && size >= wanted)))

  /** Where the decoded form is kept, and whether it was already there. A new entry can be
    * used again only if its fill was submitted to the device.
    */
  def place(ptr: DevPtr, bytes: Long, fill: DevPtr => Boolean): Option[(DevPtr, Boolean)] =
    claimed.flatMap { (base, size) =>
      pinned.get(ptr) match
        case Some(slot) =>
          if !slot.written && fill(base + slot.at) then pinned(ptr) = slot.copy(written = true)
          Some((base + slot.at, slot.written))
        case None => kept.get(ptr).map((at, _) => (base + at, true)).orElse(written(ptr, aligned(bytes), size, at => fill(base + at)).map(at => (base + at, false)))
    }

  /** A place in the part that goes round for a weight that is not there yet, if it fits. */
  private def written(ptr: DevPtr, room: Long, size: Long, fill: Long => Boolean): Option[Long] =
    // A cache that was sized to hold everything keeps what it has when an unexpected weight
    // comes. Going round would throw out, one after the other, all the weights that a pass
    // needs again.
    Option.when(room <= size - round && !(next + room > size && size >= wanted)) {
      val at = if next + room > size then round else next
      // What lies where this weight is written is no longer kept.
      kept.filterInPlace((_, held) => held(0) + held(1) <= at || held(0) >= at + room)
      if fill(at) then
        kept(ptr) = (at, room)
        next = at + room
      at
    }

private object DecodedWeights:
  /** Whether a decoded form of `bytes` is available: in the cache (`kept`), or in scratch.
    *
    * Scratch of `capacity` that holds it is taken. A larger scratch is requested (`take`) only
    * where the device has `free` bytes and `beside` more free. If the device refuses it anyway,
    * the answer is no, with no error. Where less is free, nothing is requested: a refusal makes
    * all the lending memory give it up, pass after pass, for a form that the rows are multiplied
    * without.
    */
  def afforded(kept: => Boolean, capacity: => Long, free: => Long, bytes: Long)(take: => Unit): Boolean =
    kept || ((capacity >= bytes || free >= bytes + beside(bytes)) && CudaError.unlessShort(take).isDefined)

  /** The extra memory to leave free beside a form of `bytes` in scratch: a 32nd of the form's
    * size, at most 64 MiB.
    *
    * The pass that takes the scratch goes on to allocate its other operands, and a device that
    * has a large form's bytes free to the granule refuses them. Scratch that a growing cache
    * was given (`DeviceMemory.scratch`) leaves the device with about that much free, so
    * without this margin it would be requested at every pass. A small form leaves little
    * free: a small model on a full card keeps its way.
    */
  private def beside(bytes: Long): Long = (bytes / 32).min(64L << 20)

  /** A place for good: where it is in the block, how many bytes it takes, and whether its
    * weight is written yet.
    */
  private final case class Slot(at: Long, size: Long, written: Boolean)

  /** A cache smaller than this is not worth having. */
  private val Least = 64L << 20
