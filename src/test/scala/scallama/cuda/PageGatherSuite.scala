package scallama.cuda

import scallama.CardSuite
import java.lang.foreign.{MemorySegment, ValueLayout}
import scala.util.Using

class PageGatherSuite extends CardSuite:
  test("gather preserves stored row bytes across partial, reordered and shared pages") {
    assume(scallama.Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = true, FileStore.byDefault, memory)
      try
        val pageRows = 64
        val first = 2 * pageRows - 1
        val rows = pageRows + 3
        val order = Array(1, 2, 0, 2)
        val maxRow = 1024
        val random = new java.util.Random(93)
        val hosts = Array.fill(3)(Array.fill(pageRows * maxRow / 4 + 16)(random.nextInt()))
        val pages = hosts.map { words =>
          val page = memory.pagePool.acquire(words.length * 4L)
          driver.upload(page, words)
          page
        }
        val table = memory.alloc(order.length * 8L)
        driver.upload(table, order.map(i => pages(i).address))
        val sources = hosts.map(words => MemorySegment.ofArray(words).toArray(ValueLayout.JAVA_BYTE))
        val result = memory.alloc(rows * maxRow + 32L)
        // Whole FP32 and FP16 words, packed 34-byte blocks, and byte-offset views.
        for (rowBytes, plane, lead) <- Seq((maxRow, 16, 16), (4 * 33, 4, 4), (2 * 65, 2, 2), (3 * 34, 0, 16), (34, 1, 1)) do
          val words = Array.fill(Math.ceilDiv(lead + rows * rowBytes + 8, 4))(-1)
          driver.upload(result, words)
          kernels.gatherPages(table, result + lead, pageRows, first, rows, rowBytes, plane)
          driver.download(result, words)
          val actual = MemorySegment.ofArray(words).toArray(ValueLayout.JAVA_BYTE)
          val expected = Array.fill[Byte](actual.length)(-1)
          for i <- 0 until rows do
            val row = first + i
            val src = sources(order(row / pageRows))
            System.arraycopy(src, plane + row % pageRows * rowBytes, expected, lead + i * rowBytes, rowBytes)
          assert(actual.sameElements(expected), clues(rowBytes, plane, lead, actual.indices.find(i => actual(i) != expected(i))))
      finally
        kernels.unload()
        memory.release()
    }
  }
