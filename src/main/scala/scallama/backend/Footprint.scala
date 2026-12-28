package scallama.backend

import scala.annotation.unroll

/** What a model needs of a device's memory before it can answer one request, at the least.
  * This is its weights as they will lie on the device, the scratch of one pass, and the keys
  * and values of one sequence at its context. Each part is counted low where its size is not
  * known exactly. A weight is counted at its size in the file or as float16, whichever is
  * less. Only the scratch that every pass has is counted. So a model that this refuses could
  * not have been loaded. Weights of at most `packed` bytes share blocks in slabs. Their sizes
  * are summed and the total is counted as pages once. This is a lower bound, because the
  * tails of the slabs are not counted. A driver gives out a large block in whole pages. On
  * an RTX A4000, the weights of gemma3:4b (3.32 GB) took 3.83 GB that way. A weight larger
  * than a page is counted in whole pages where the device has shown what a page is. The
  * device also needs things this does not count: the kernels, the trials at load, scratch
  * that is made later, the scratch of an image or sound encoder, and the cuBLAS library. So
  * a model that this lets through can still fail later.
  *
  * Further requests need a cache each, but they are let in as memory allows, so they are not
  * counted. A model has to be able to answer one request.
  *
  * @param tensors   bytes of each weight on the device
  * @param scratch   bytes of the activations of the largest pass and of the logits
  * @param layers    what each layer caches of a sequence
  * @param context   the context a sequence is to have
  * @param page      the unit in which the driver gives out a large block (1: nothing is rounded)
  * @param packed    tensors of at most this many bytes share blocks; 0 means none do
  * @param padding   bytes of padding after the data of a weight, as a placement has it; 0 means no padding
  * @param alignment the multiple that a placement starts at; 1 means no alignment
  * @param sharedPages the physical allocation for pages, when slots use shared pages
  * @param recurrent state allocations and reserves for a model that counts them at admission
  */
final case class Footprint(
  tensors: Seq[Long],
  scratch: Long,
  layers: Seq[Footprint.Cached],
  context: Int,
  page: Long = 1,
  packed: Long = 0,
  padding: Long = 0,
  alignment: Long = 1,
  sharedPages: Option[PageAllocation] = None,
  @unroll recurrent: Option[Footprint.Recurrent] = None
):
  import Footprint.*
  import scallama.Sizes.aligned

  /** Bytes the weights take on the device. A weight larger than a page is counted in whole
    * pages. The sizes of weights of at most `packed` bytes are summed and counted as pages
    * once. The tails of the slabs are not counted, so this is a lower bound.
    */
  val weights: Long =
    def placed(bytes: Long): Long = aligned(Math.addExact(bytes, padding), alignment)
    def isShared(bytes: Long): Boolean = packed > 0 && placed(bytes) <= packed
    def rest(bytes: Long): Long =
      val size = Math.addExact(bytes, padding)
      if size > page then aligned(size, page) else size
    val shared = tensors.filter(isShared).map(placed).foldLeft(0L)(Math.addExact)
    tensors.filterNot(isShared).map(rest).foldLeft(aligned(shared, page))(Math.addExact)

  private def rows(positions: Int): Long = layers.foldLeft(0L) { (total, l) =>
    Math.addExact(total, Math.multiplyExact(2L, Math.multiplyExact(l.rowBytes, Math.min(positions, l.window).toLong)))
  }

  /** Bytes the KV allocations take for one sequence, or for several independent prefixes. */
  def cache(positions: Int): Long = cache(positions, 1)
  def cache(positions: Int, slots: Int): Long =
    PageAllocation.slotBytes(sharedPages, positions, slots)(rows(positions))

  /** A shared page holds 64 rows of every layer in both planes. */
  def withSharing(active: Boolean): Footprint =
    copy(sharedPages = Option.when(active)(PageAllocation.single(rows(KvPages.BlockSize))))

  /** The first slot needs its live state before any mark or verification copy is taken. */
  private[backend] val state: Long = recurrent.fold(0L)(_.planes.map(aligned(_, page)).foldLeft(0L)(Math.addExact))

  /** Everything counted, with a context of `positions`. */
  def needs(positions: Int): Long = Math.addExact(Math.addExact(weights, scratch), Math.addExact(state, cache(positions)))

  /** The largest context below the one asked for, in steps of `Step`, whose `needs` is at
    * most `free` bytes. None if not even the smallest step fits.
    */
  def largestContext(free: Long): Option[Int] =
    ((context - 1) / Step * Step to Step by -Step).find(needs(_) <= free)

  /** Why the model cannot be loaded with the device's `memory`, if it cannot. */
  def refusal(memory: MemoryUse): Option[String] =
    Option.when(needs(context) > memory.free) {
      val live = if state == 0 then "" else s", live state ${gb(state)}"
      val fixed = if state == 0 then "weights and their scratch" else "weights, scratch and live state"
      val counted = s"with a context of $context it needs at least ${gb(needs(context))} of GPU memory (weights ${gb(weights)}, " +
        s"the keys and values of one request ${gb(cache(context))}, scratch ${gb(scratch)}$live), and ${gb(memory.free)} of ${gb(memory.total)} are free"
      val instead = largestContext(memory.free).fold(
        if needs(0) > memory.free then s"Even the $fixed do not fit: a smaller model or quantization, or a GPU with more free memory, is needed."
        else s"The $fixed fit, but no context of ${Step min context} or more beside them: a smaller model or quantization, or a GPU with more free memory, is needed.",
      )(positions => s"A context of $positions or less may fit (--context $positions); a larger one cannot.")
      val advice = if needs(0) > memory.free then "Free device memory before trying again." else scallama.Messages.otherPrograms
      s"The model does not fit this GPU: $counted. $instead $advice"
    }

object Footprint:
  /** Each slot starts with one live state. When deciding how far the context can grow,
    * allow for all the marks of every slot, scratch and staging, and a cache being replaced.
    */
  final case class Recurrent(planes: Seq[Long], marks: Int, reserve: Long, growsAbove: Int)

  /** What a layer caches of a sequence. It holds `rowBytes` bytes of keys for a position and
    * the same number of bytes of values, for at most the last `window` positions.
    */
  final case class Cached(rowBytes: Long, window: Int)

  /** The step size in which a smaller context is proposed. */
  val Step = 256

  /** Device memory that caches and experts leave free for scratch that grows after the load. */
  val ScratchReserve: Long = 3L << 29

  private def gb(bytes: Long): String = f"${bytes / 1e9}%.2f GB"
