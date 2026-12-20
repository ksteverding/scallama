package scallama.cuda

import scala.collection.mutable
import scallama.backend.MemoryUse

private[cuda] trait DeviceBlocksFixture extends munit.Assertions:
  protected val mib = 1L << 20
  protected val granule = 2 * mib
  protected val fourGiB = 4L << 30
  protected val small = mib / 4

  protected class Blocks(total: Long = fourGiB) extends DeviceBlocks:
    val live = mutable.Map.empty[DevPtr, Long]
    var next = granule
    def memory = MemoryUse(total - live.values.sum, total)
    def synchronize(): Unit = ()
    def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = fail("unexpected upload")
    def alloc(bytes: Long): DevPtr =
      val rounded = Math.ceilDiv(bytes, granule) * granule
      if rounded > memory.free then throw CudaError("shortage", outOfMemory = true)
      val base = DevPtr(next)
      next += rounded
      live(base) = rounded
      base
    def free(ptr: DevPtr): Unit = assert(live.remove(ptr).isDefined, s"invalid driver free at ${ptr.address}")

