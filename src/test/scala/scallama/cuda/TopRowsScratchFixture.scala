package scallama.cuda

import scallama.Top
import scallama.backend.MemoryUse
import scala.collection.mutable
import scala.util.Using

/** Counts live allocations in the real top-row arena without sampling whole-card memory. */
private[scallama] object TopRowsScratchFixture:
  def liveBlocks(): (Int, Int, Int) =
    val live = mutable.Set.empty[DevPtr]
    val (small, grown) = Using.Manager { use =>
      val driver = use(Driver())
      val blocks = new DeviceBlocks:
        def memory: MemoryUse = driver.memory
        def synchronize(): Unit = driver.synchronize()
        def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = driver.upload(dst, src)
        def alloc(bytes: Long): DevPtr =
          val ptr = driver.alloc(bytes)
          live += ptr
          ptr
        def free(ptr: DevPtr): Unit =
          driver.free(ptr)
          live -= ptr
          ()

      val arena = DeviceMemory(blocks)
      val _ = use[AutoCloseable](() => arena.release())
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, arena)
      val _ = use[AutoCloseable](() => kernels.unload())
      val top = TopRows(driver, arena, kernels)
      val width = 512
      val logits = Array.tabulate(width * 4)(i => -(i % width).toFloat)
      val input = driver.alloc(logits.length * 4L)
      val _ = use[AutoCloseable](() => driver.free(input))
      driver.upload(input, logits, logits.length)

      def rankRows(rows: Int): Unit =
        val _ = top(input, rows, width, 1) { (at, n) =>
          (0 until n).map { row =>
            val scores = new Array[Float](width)
            driver.download(at.floats(row.toLong * width), scores)
            Top.of(scores, 1)
          }
        }

      rankRows(1)
      val small = live.size
      rankRows(4)
      (small, live.size)
    }.get
    (small, grown, live.size)
