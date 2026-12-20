package scallama.cuda

import scala.collection.mutable

/** Work reserved alongside a partial expert pool. The engine thread assigns ranges
  * to operands and sequence state. A range is returned only at the usual synchronized
  * release. A gap between live ranges is immediately reusable, including after a
  * rollback. The first 256 bytes keep the owning allocation distinct from every lease.
  */
private[cuda] final class ExpertWorkspace(base: DevPtr, bytes: Long):
  private val end = base.address + bytes
  private val live = mutable.TreeMap(base.address -> 256L, end -> 0L)

  def take(bytes: Long): DevPtr =
    require(bytes >= 0)
    val size = Math.multiplyExact(Math.ceilDiv(bytes.max(1L), 256L), 256L)
    val gaps = live.iterator.zip(live.keysIterator.drop(1)).map { case ((at, length), next) =>
      val first = at + length
      (first, next - first)
    }
    gaps.filter(_._2 >= size).minByOption(_._2).map { (at, _) =>
      live(at) = size
      DevPtr(at)
    }.getOrElse(throw CudaError(s"expert workspace has no range of $size bytes", outOfMemory = true))

  def owns(at: DevPtr): Boolean = at.address > base.address && at.address < end && live.contains(at.address)

  def giveBack(at: DevPtr): Unit = live.remove(at.address): Unit
