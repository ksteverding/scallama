package scallama.cuda

import java.lang.foreign.Arena
import scala.collection.mutable
import scala.util.Using
import scallama.{CardSuite, dot, ExpertFixture, Fixtures}
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.{Dequant, GgmlType}

class Q8TileShapesSuite extends CardSuite:
  import Q8TileShapes.Product
  // The kernels may have to be compiled first.
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")
  private lazy val asyncCopies = Fixtures.hasCuda && Using.resource(Driver())(_.hasAsyncCopies)

  test("the blocks of every shape to choose from cover the product and fit the card") {
    for
      // The shared memory of a block on a GeForce card and on an H100, and the smallest and largest cards with such tiles.
      (multiprocessors, room) <- Seq(8 -> 101376, 14 -> 101376, 80 -> 101376, 188 -> 101376, 132 -> 232448)
      rows <- Seq(1, 16, 17, 2048, 10752, 128000)
      cols <- Seq(64, 448, 10752)
      eights <- Seq(1, 2, 7, 20, 64, 512)
      product = Product(rows, cols, eights, aligned = eights % 2 == 0)
      s <- Q8TileShapes.shapes(product, multiprocessors, room)
    do
      def clue = clues(product, multiprocessors, s)
      assert(s.down * s.rows >= rows && (s.down - 1) * s.rows < rows, clue)
      assert(s.splits * s.eights >= eights && (s.splits - 1) * s.eights < eights, clue)
      assert(s.tall % s.crew.tiles == 0 && s.wide * 4 >= s.eights, clue)
      assert(s.warps <= s.crew.warps && s.shared <= room, clue)
  }

  test("a product is the same to the bit in blocks of every shape, and near the one of the decoded weights") {
    assume(asyncCopies, "needs a compile target with cp.async")
    Using.resources(Driver(), Arena.ofConfined()) { (driver, host) =>
      val memory = DeviceMemory(driver)
      val k = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        // Rows and inputs that end inside a tile, columns that end inside a part of 128 or 256, and weights that begin inside 16 bytes.
        for (rows, cols, n, offset) <- Seq((133, 192, 130, 0), (19, 64, 33, 4), (301, 448, 57, 12), (1000, 1088, 16, 8), (40, 512, 1, 0), (700, 256, 300, 0)) do
          val tensor = ExpertFixture.quantized("w", IArray(rows, cols), GgmlType.Q8_0, 73, host)
          val decoded = Dequant.all(tensor)
          val w = memory.alloc(tensor.data.byteSize() + 32) + offset
          driver.upload(w, tensor.data)
          // Every group peaks at 127 times a binary scale, so quantization preserves every input.
          val inputs = Array.tabulate(n * cols) { i =>
            val code = if i % 32 == 0 then 127 else (i * 23 + i / cols * 11) % 251 - 125
            Math.scalb(code.toFloat, i / 32 % 4 - 5)
          }
          val expected = Array.tabulate(n * rows)(i => dot(inputs, i / rows * cols, decoded, i % rows * cols, cols).toFloat)
          val groups = cols / 32
          val x = memory.alloc(inputs.length * 4L)
          driver.upload(x, inputs, inputs.length)
          val input = Products.Quantized(memory.alloc(inputs.length.toLong), memory.alloc(n.toLong * groups * 4L), memory.alloc(n.toLong * groups * 4L))
          k.quantize.launch(Kernels.blocks(groups, 8), n, 256)(x, input.values, input.scales, input.sums, cols)
          val out = memory.alloc((expected.length + 1) * 4L)
          val product = Product(rows, cols, Kernels.blocks(n, Q8TileShapes.InputRows), aligned = offset == 0)
          def made(shape: Q8TileShapes.Shape): Array[Float] =
            val got = Array.fill(expected.length + 1)(Float.NaN)
            driver.upload(out, got, got.length)
            k.directTiles.launch(shape, DevWeight(w, GgmlType.Q8_0, rows, cols), input, out, n)
            driver.download(out, got)
            assert(got.last.isNaN, clues("written behind the last sum", shape))
            got.init
          val shapes = Seq(4, 20, 80).flatMap(Q8TileShapes.shapes(product, _, driver.sharedMemory)).distinct
          intercept[IllegalArgumentException](k.directTiles.launch(shapes.head, DevWeight(w + 2, GgmlType.Q8_0, rows, cols), input, out, n))
          val first = made(shapes.head)
          val err = Fixtures.relativeError(first, expected)
          assert(err < 1e-5, clues(rows, cols, n, offset, err))
          for shape <- shapes.tail do
            val got = made(shape)
            assertEquals(got.indices.count(i => got(i) != first(i)), 0, clues(rows, cols, n, offset, shape))
      finally
        k.unload()
        memory.release()
    }
  }

  test("a pass that the device is given ahead has blocks with the shared memory of the launch") {
    assume(asyncCopies, "needs a compile target with cp.async")
    val (rows, cols, n) = (300, 1024, 12)
    val random = scala.util.Random(79)
    val inputs = Vector.fill(8)(Array.fill(n * cols)(random.nextGaussian().toFloat))
    def passes(gpu: CudaBackend): Vector[Vector[Float]] = Using.resource(Arena.ofConfined()) { host =>
      val w = gpu.weight(ExpertFixture.quantized("w", IArray(rows, cols), GgmlType.Q8_0, 80, host))
      val (x, out, cache) = (gpu.alloc(n * cols), gpu.alloc(n * rows), gpu.kvCache(32, Seq(8)))
      val counts = mutable.Map.empty[String, Int]
      val made = inputs.zipWithIndex.map { (input, i) =>
        EncoderCounters.counting(counts)(gpu.launchEarly("a product a pass", Seq(cache -> i), () => ()) {
          gpu.write(x, input, input.length)
          gpu.matmul(x, n)(w -> out)
          val result = new Array[Float](n * rows)
          gpu.read(out, 0, result)
          result.toVector
        })
      }
      assert(counts.keys.exists(_.startsWith("crew_q8_0_")), clues(counts))
      made
    }
    Using.resources(CudaBackend(productsBy = Some("larger-tiles")), CudaBackend(productsBy = Some("larger-tiles"), foresight = false)) { (ahead, walked) =>
      assertEquals(passes(ahead), passes(walked))
      assert(ahead.foreseenPasses.exists(_.launched > 0), clues(ahead.foreseenPasses))
    }
  }
