package scallama.cuda

import scallama.backend.Footprint
/** Layers with experts of equal size share an expert pool. Each pool must be able to route at
  * least one token through any of its layers, even when that leaves less room for the KV cache.
  */
private object ExpertPools:
  final case class Size(bytes: Long, count: Int, used: Int)

  def minimum(sizes: Seq[Size]): Long = sizes.map(s => s.used * s.bytes).sum

  def shortage(floor: Long, free: Long, cap: Option[Long]): Option[String] =
    Option.when(free < floor || cap.exists(_ < floor)) {
      s"one token needs at least $floor bytes of expert slots. The GPU has $free bytes free" +
        cap.fold("")(bytes => s" and the expert cache cap has $bytes bytes left")
    }

  def slots(sizes: Seq[Size], staging: Long, free: Long, outstanding: Long, cap: Option[Long]): Seq[Int] =
    val payload = sizes.map(s => s.count * s.bytes).sum
    val floor   = minimum(sizes)
    shortage(floor, free, cap).foreach(reason => throw IllegalArgumentException(reason))
    val available = cap.fold((free - outstanding).max(0L) - Footprint.ScratchReserve)(_.min(free))
    if available >= payload then sizes.map(_.count)
    else
      // A batched pass may stage a whole layer. A single token can use just the pool.
      val afterStaging = if cap.isDefined then available else available.max(0L) - staging
      val extra = (afterStaging.max(0L) - floor).max(0L)
      sizes.map { size =>
        val spare = size.count - size.used
        size.used + (if extra == 0 then 0 else (BigInt(extra) * spare / (payload - floor)).toInt)
      }

  /** A split pass can run with no resident expert slots. It reserves one stage for every layer
    * to reuse if the stage fits next to the outstanding KV and scratch. Otherwise, misses that
    * bypass the pool are computed on the CPU, including in a prompt. A cap limits only the
    * resident bytes.
    */
  final case class Partial(slots: Seq[Int], staging: Long)

  def partial(sizes: Seq[Size], staging: Long, free: Long, outstanding: Long, cap: Option[Long]): Partial =
    val spare = (free - outstanding - Footprint.ScratchReserve).max(0L)
    val stage = if spare >= staging then staging else 0L
    val available = cap.fold(spare - stage)(_.min(spare - stage)).max(0L)
    val total = sizes.map(s => s.bytes * s.count).sum
    Partial(sizes.map(s => (BigInt(available.min(total)) * s.count / total).toInt), stage)

  /** Predicted bytes of experts on the card once a partial pool serves, when its `slots` have
    * been allocated and so many bytes are `free`. The workspace next to them is lent until
    * something needs it.
    */
  def onCard(slots: Long, free: Long, outstanding: Long, cap: Option[Long], libraryCode: Long = 0L): Long =
    val most = slots + workspace(work(free, outstanding, 0L), libraryCode).headOption.getOrElse(0L)
    cap.fold(most)(_.min(most))

  /** What the workspace next to the pools must hold: the caches and state still to come, the
    * scratch, and the `stage` of a pool filled by use, limited to the bytes that are `free`.
    */
  def work(free: Long, outstanding: Long, stage: Long): Long = free.min(outstanding + Footprint.ScratchReserve + stage)

  /** Sizes to ask the driver for as the workspace next to a partial pool, largest first. A
    * driver keeps some free memory for itself, and how much differs by machine: a headless
    * card granted a block that left 8 MiB free, while a card that also drove a desktop refused
    * every block that left less than about 256 MiB. Start with up to 128 MiB left over and
    * leave 64 MiB more each time, up to 512 MiB. A smaller workspace would no longer hold
    * what the pool was planned next to, so a refusal of the last size is a shortage.
    */
  def workspace(available: Long, libraryCode: Long): Seq[Long] =
    // Lending returns ranges within this block. A library module needs physical memory
    // outside the block, so keep its share of the scratch reserve next to the driver margin.
    val room = (available - libraryCode).max(0L)
    val first = room - (128L << 20).min(room / 4)
    Iterator.iterate(first)(_ - (64L << 20)).takeWhile(bytes => bytes > ExpertWorkspace.Alignment && bytes >= first / 2).take(7).toSeq

  /** The same sizes for when the workspace must be allocated. If there are none to try, the
    * card is short of memory.
    */
  def workspaceOrShortage(available: Long, libraryCode: Long): Seq[Long] =
    val sizes = workspace(available, libraryCode)
    if sizes.isEmpty then throw CudaError("no device memory left for the expert workspace", outOfMemory = true)
    sizes

  /** What the longest contexts leave for staging experts of `bytes` each: a layer's `count`
    * experts, or the single expert that `exact` products need at a time. Exact products cannot
    * go without that stage, so exact mode keeps a page each for keys and values; the first
    * cache may be shorter than the one planned and lose more to whole pages.
    */
  def stage(bytes: Long, count: Int, exact: Boolean, page: Long): Long = if exact then bytes + 2 * page else bytes * count

  def exact(sizes: Seq[Size], free: Long, outstanding: Long, cap: Option[Long]): Partial =
    val piece = sizes.map(_.bytes).max
    val plan = partial(sizes, piece, free, outstanding, cap)
    require(plan.staging == piece, s"exact CUDA needs room to stage one expert ($piece bytes) beside KV and scratch")
    plan
