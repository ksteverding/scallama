package scallama.cuda

/** Layers with equally sized experts share a pool. Each pool must be able to route at
  * least one token through any of its layers, even when that leaves less room for KV.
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
    val available = cap.fold((free - outstanding).max(0L) - ExpertCache.ScratchReserve)(_.min(free))
    if available >= payload then sizes.map(_.count)
    else
      // A batched pass may stage a whole layer. A single token can use just the pool.
      val afterStaging = if cap.isDefined then available else available.max(0L) - staging
      val extra = (afterStaging.max(0L) - floor).max(0L)
      sizes.map { size =>
        val spare = size.count - size.used
        size.used + (if extra == 0 then 0 else (BigInt(extra) * spare / (payload - floor)).toInt)
      }

  /** A split pass can run with zero resident slots. Reserve one stage for reuse by every
    * layer if it fits alongside the outstanding KV and scratch. Otherwise misses that bypass the pool
    * stay on the processor, including in a prompt. A cap limits resident bytes alone.
    */
  final case class Partial(slots: Seq[Int], staging: Long)

  def partial(sizes: Seq[Size], staging: Long, free: Long, outstanding: Long, cap: Option[Long]): Partial =
    val spare = (free - outstanding - ExpertCache.ScratchReserve).max(0L)
    val stage = if spare >= staging then staging else 0L
    val available = cap.fold(spare - stage)(_.min(spare - stage)).max(0L)
    val total = sizes.map(s => s.bytes * s.count).sum
    Partial(sizes.map(s => (BigInt(available.min(total)) * s.count / total).toInt), stage)

  def exact(sizes: Seq[Size], free: Long, outstanding: Long, cap: Option[Long]): Partial =
    val piece = sizes.map(_.bytes).max
    val plan = partial(sizes, piece, free, outstanding, cap)
    require(plan.staging == piece, s"exact CUDA needs room to stage one expert ($piece bytes) beside KV and scratch")
    plan
