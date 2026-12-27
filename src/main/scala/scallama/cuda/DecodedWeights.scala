package scallama.cuda

import scallama.backend.Footprint
import scala.collection.mutable
import scallama.cuda.CudaBackend.DevWeight

/** Weights in the float16 form the batched products take, kept in device memory that nothing
  * else needs. A quantized weight is decoded for every batch it is multiplied with; what is
  * kept here is not decoded again.
  *
  * The memory is one block. At its front are the weights that were given a place for good
  * (`pin`): all of a small model's, and of a larger one those for which it pays most, by
  * what the calibration measured. The rest of the block is written round and round by the
  * other weights: one that does not fit behind the last goes to the beginning of that part,
  * over the ones written there longest ago. So it holds the layers used last, which is what
  * a long pass needs: it takes its batches through one layer before the next.
  *
  * @param allowed whether the device's spare memory is this cache's to take; asked once
  * @param most    the most memory the cache takes, whatever is spare
  */
private final class DecodedWeights(memory: DeviceMemory, allowed: () => Boolean, most: Long = Long.MaxValue):
  import DecodedWeights.*

  private var reserved = 0L
  private var wanted   = 0L

  /** Keeps `bytes` of device memory out of the cache, for what will be allocated later. */
  def reserve(bytes: Long): Unit = reserved += bytes

  /** Says that weights whose decoded forms take `bytes` together will be asked for. */
  def expect(bytes: Long): Unit = wanted += bytes + Alignment * (bytes / (1L << 20) + 1)

  /** The cache's memory and its size, once that is decided: when a weight is first decoded
    * for a batch. It is what the expected weights would take, or half of what is free then beyond
    * what is reserved and a margin for scratch; nothing if that is little, or cannot be had.
    * It is given back for good when the device runs out of memory.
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

  /** How much of the weights' decoded form the cache holds at most, and how much there is;
    * asking decides the size of the cache, as a first use does.
    */
  def room: (Long, Long) = (claimed.fold(0L)(_(1)), wanted)

  private def claimed: Option[(DevPtr, Long)] =
    if !asked then
      asked = true
      val size = Seq(wanted, most, (memory.free - reserved - Footprint.ScratchReserve) / 2).min / Alignment * Alignment
      if allowed() && size >= Least then
        try block = Some(memory.alloc(size) -> size)
        catch case e: CudaError if e.outOfMemory => ()
    block

  /** The weights with a place for good, in the order of the places, and whether a place
    * has been written; and where each of the others is in the part that goes round, with
    * how much of it, in the order of writing.
    */
  private val pinned = mutable.LinkedHashMap.empty[DevPtr, Slot]
  private val kept   = mutable.LinkedHashMap.empty[DevPtr, (Long, Long)]
  private var next   = 0L

  /** Where the part of the block begins that goes round. */
  private def round: Long = pinned.lastOption.fold(0L)((_, slot) => slot.at + slot.size)

  private def aligned(bytes: Long): Long = (bytes + Alignment - 1) / Alignment * Alignment

  /** Gives the weights at these addresses, with the bytes of their decoded forms, places
    * for good, in this order and as far as the block has room. Deciding this decides the
    * size of the cache, as a first use does.
    */
  def pin(weights: Seq[(DevPtr, Long)]): Unit =
    for (_, size) <- claimed; (ptr, bytes) <- weights if !pinned.contains(ptr) && round + aligned(bytes) <= size do
      pinned(ptr) = Slot(round, aligned(bytes), written = false)
    kept.clear()
    next = round

  /** The bytes of the block that are places for good. */
  def forGood: Long = round

  /** Whether the decoded form of the weights at `ptr` is at hand: in a place for good
    * (written or not: it is written once), or still where it was written last.
    */
  def holds(ptr: DevPtr): Boolean = block.isDefined && (pinned.contains(ptr) || kept.contains(ptr))

  /** Whether a weight can be held, now or later: the cache has memory, or has not been
    * asked for it yet. A cache that was refused its memory or gave it back holds nothing
    * from then on, so what says no here stays no.
    */
  def mayHold: Boolean = !asked || block.isDefined

  /** Whether `w` can be had as float16 now: it is (not `decoded`), or its decoded form has or gets a place here (not
    * if staged: the address may hold other weights later), or `scratch` holds it, which is then taken for the pass at
    * hand. A product asks where it chooses its way (`Products.usable`), before anything of it is launched: without
    * the form the rows are multiplied by the format's own kernels, which take no memory.
    */
  def affords(w: DevWeight, decoded: Boolean, scratch: DeviceMemory#Scratch): Boolean =
    val bytes = 2L * w.rows * w.cols
    !decoded || DecodedWeights.afforded(!w.staged && places(w.ptr, aligned(bytes)), scratch.atHand, memory.free, bytes)(memory.sparing(scratch(bytes)): Unit)

  /** Whether `place` finds or makes a place for a weight whose form takes `room`; the first question decides the size of the cache. */
  private def places(ptr: DevPtr, room: Long): Boolean =
    claimed.exists((_, size) => pinned.contains(ptr) || kept.contains(ptr) || (room <= size - round && !(next + room > size && size >= wanted)))

  /** Where the decoded form is kept and whether it was already there. A new entry is
    * reusable only if its fill was submitted to the device.
    */
  def place(ptr: DevPtr, bytes: Long, fill: DevPtr => Boolean): Option[(DevPtr, Boolean)] =
    claimed.flatMap { (base, size) =>
      pinned.get(ptr) match
        case Some(slot) =>
          if !slot.written && fill(base + slot.at) then pinned(ptr) = slot.copy(written = true)
          Some((base + slot.at, slot.written))
        case None => kept.get(ptr).map((at, _) => (base + at, true)).orElse(written(ptr, aligned(bytes), size, at => fill(base + at)).map(at => (base + at, false)))
    }

  /** A place in the part that goes round for a weight that is not there, if it fits. */
  private def written(ptr: DevPtr, room: Long, size: Long, fill: Long => Boolean): Option[Long] =
    // A cache that was to hold everything keeps what it has when a weight comes that was
    // not expected: going round would throw out, one after the other, all that a pass
    // needs again.
    Option.when(room <= size - round && !(next + room > size && size >= wanted)) {
      val at = if next + room > size then round else next
      // What lies where this one is written is no longer kept.
      kept.filterInPlace((_, held) => held(0) + held(1) <= at || held(0) >= at + room)
      if fill(at) then
        kept(ptr) = (at, room)
        next = at + room
      at
    }

private object DecodedWeights:
  private val Alignment = 256L

  /** Whether a decoded form of `bytes` is at hand: `kept` in the cache, or in scratch. Scratch of `capacity` that holds
    * it is taken; a larger one is asked for (`take`) only where the device has so much `free` and `beside` more, and
    * one it refuses all the same is none, and no error. Where less is free nothing is asked: a refusal has all that
    * lends memory give it up, pass after pass, for a form the rows are multiplied without.
    */
  def afforded(kept: => Boolean, capacity: => Long, free: => Long, bytes: Long)(take: => Unit): Boolean =
    kept || ((capacity >= bytes || free >= bytes + beside(bytes)) && CudaError.unlessShort(take).isDefined)

  /** What a form of `bytes` in scratch leaves free, a 32nd of itself and 64 MiB at the most: the pass that takes it
    * goes on to allocate its other operands, and a device that has a large form's bytes to the granule refuses them.
    * Scratch that a growing cache was given (`DeviceMemory.scratch`) leaves the device about there, so without this
    * it would be asked for at every pass. A small form leaves little: a small model on a full card keeps its way.
    */
  private def beside(bytes: Long): Long = (bytes / 32).min(64L << 20)

  /** A place for good: where in the block, how much, and whether it holds its weight yet. */
  private final case class Slot(at: Long, size: Long, written: Boolean)

  /** A cache smaller than this is not worth having. */
  private val Least = 64L << 20
