package scallama.cuda

import scallama.backend.PageAllocation

/** A slab spans whole driver granules. The choice is the smallest block whose unused tail
  * is at most 3%, or the best fill within the limit. A single allocation can take at most
  * 1/256 of the initially free memory (16 MiB on a free 4 GiB card), unless one page alone
  * needs more.
  */
private[cuda] object KvSlabs:
  def apply(bytes: Long, granule: Long, free: Long): PageAllocation =
    // Every layer has 64 rows per plane. The page stride keeps the 16-byte FP16 vector loads
    // aligned at every interior page base, and therefore also the 8-byte Q8 loads.
    require(bytes >= 0 && bytes % 16 == 0 && granule > 0 && free >= 0)
    if bytes % granule == 0 then PageAllocation.single(bytes)
    else
      val least = Math.ceilDiv(bytes, granule)
      val most = least.max(free / 256 / granule)
      def candidate(units: Long) =
        val block = Math.multiplyExact(units, granule)
        PageAllocation(bytes, block / bytes, block)
      def waste(plan: PageAllocation) = (plan.slabBytes % bytes).toDouble / plan.slabBytes
      def choices = (least to most).iterator.map(candidate)
      choices.find(waste(_) <= 0.03).getOrElse(choices.minBy(waste))
