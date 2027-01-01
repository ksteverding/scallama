package scallama.cuda

import java.lang.Float.{floatToFloat16, floatToRawIntBits}
import java.lang.foreign.Arena
import java.nio.ByteOrder
import scallama.{CardSuite, Fixtures}
import scallama.backend.StablePass
import scallama.cuda.Calibration.{Measured, Route, Sample}
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.GgmlType
import scala.concurrent.duration.Duration
import scala.util.{Try, Using}

class PrefillResidencyCudaSuite extends CardSuite:
  override val cardLimit = Duration(3, "min")

  test("the fresh plan applies when decoded-weight caching is disabled") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val library = Try(Cublas(driver)).toOption
      assume(library.isDefined, "needs the float16 cuBLAS route")
      Using.resource(library.get) { blas =>
        val memory = DeviceMemory(driver)
        val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
        try
          val format = GgmlType.MXFP4
          val (rows, cols, inputs) = (32, 256, 16)
          val weight = DevWeight(memory.alloc(format.byteSize(rows.toLong * cols)), format, rows, cols)
          val cache = DecodedWeights(memory, () => false)
          cache.expect(64L << 20)
          val store = MeasureStore(FileStore(None), "batch route")
          val times = Measured(Seq(Sample(Route.RowWise, inputs, 1), Sample(Route.Float16, inputs, 0.1)), Seq(inputs -> None), decoding = 8)
          store(s"product $format $rows $cols $inputs") = times.written
          val old = s"product $format $rows $cols, $inputs rows, at work pinned=0/1 rotating=false"
          store(old) = Route.Float16.name
          val products = Products(driver, memory, kernels, Some(blas), 9, None, None, cache, remembered = Some(store), rowWarps = Some(1))
          products.calibrate(Seq(Seq(weight -> inputs)))
          assertEquals(products.route(weight, inputs), Route.RowWise)
          assertEquals(times.plan(0).route(inputs), Route.Float16)
          assert(!cache.holds(weight.ptr))
          assertEquals(products.repeating(4)(products.route(weight, inputs)), Route.RowWise)
          assertEquals(store(old), Some(Route.Float16.name))
        finally scallama.backend.Closing.inOrder(() => kernels.unload(), () => memory.release())
      }
    }
  }

  test("the plan changes when a weight enters the decoded-weight cache") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val library = Try(Cublas(driver)).toOption
      assume(library.isDefined, "needs the float16 cuBLAS route")
      Using.resource(library.get) { blas =>
        val memory = DeviceMemory(driver)
        val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
        try
          val format = GgmlType.MXFP4
          // Decoded, the weight is larger than what the cache has for places for good beside
          // one group, and smaller than the cache: it is given no place, and can be written.
          val (rows, cols, inputs) = (81920, 256, 16)
          val decodedBytes = 2L * rows * cols
          val weight = DevWeight(memory.alloc(format.byteSize(rows.toLong * cols)), format, rows, cols)
          val ring = 64L << 20
          val cache = DecodedWeights(memory, () => true, most = ring)
          cache.expect(2 * ring)
          val store = MeasureStore(FileStore(None), "batch route")
          val times = Measured(Seq(Sample(Route.RowWise, inputs, 1), Sample(Route.Float16, inputs, 0.1)), Seq(inputs -> None), decoding = 8)
          store(s"product $format $rows $cols $inputs") = times.written
          val old = s"product $format $rows $cols, $inputs rows, at work pinned=0/1 rotating=true"
          store(old) = Route.RowWise.name
          val products = Products(driver, memory, kernels, Some(blas), 9, None, None, cache, remembered = Some(store), rowWarps = Some(1))
          products.calibrate(Seq(Seq(weight -> inputs)))
          assume(cache.heldBytes == ring, "needs spare device memory for the decoded-weight cache")
          assertEquals(products.route(weight, inputs), Route.RowWise)
          for batches <- 1 to 4 do assertEquals(times.plan(1.0 / batches).route(inputs), Route.RowWise)
          assertEquals(times.plan(0).route(inputs), Route.Float16)
          assert(!cache.holds(weight.ptr))
          // A batch later the weight is decoded into the cache.
          assert(cache.place(weight.ptr, decodedBytes, _ => true).exists((_, there) => !there))
          assert(cache.holds(weight.ptr))
          assertEquals(products.route(weight, inputs), Route.Float16)
          assertEquals(store(old), Some(Route.RowWise.name))
        finally scallama.backend.Closing.inOrder(() => kernels.unload(), () => memory.release())
      }
    }
  }

  test("fixed prefill produces the same bits before fill, after a hit and after eviction") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val library = Try(Cublas(driver)).toOption
      assume(library.isDefined, "needs the float16 cuBLAS route")
      Using.resources(library.get, Arena.ofConfined()) { (blas, host) =>
        val memory = DeviceMemory(driver)
        val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
        try
          val (rows, cols, inputs) = (16, 256, 64)
          val format = GgmlType.Q8_0
          val bytes = format.byteSize(rows.toLong * cols)
          val matrix = host.allocate(bytes, 64)
          val packed = matrix.asByteBuffer().order(ByteOrder.LITTLE_ENDIAN)
          // Only column one contributes. Its activation survives binary16 exactly but
          // rounds to zero as int8 next to the value 1 in column zero.
          for row <- 0 until rows do
            val at = row * (cols / format.blockElems) * format.blockBytes
            val _ = packed.putShort(at, floatToFloat16(1f))
            val _ = packed.put(at + 3, 1.toByte)
          val ptr = memory.alloc(bytes + 16)
          driver.upload(ptr, matrix)
          val transient = DevWeight(ptr, format, rows, cols)
          val ring = 64L << 20
          val cache = DecodedWeights(memory, () => true, most = ring)
          cache.expect(2 * ring)
          val times = Measured(Seq(Sample(Route.RowWise, inputs, 0.6), Sample(Route.Float16, inputs, 0.1)), Seq(inputs -> None), decoding = 1.0)
          val products = Products(driver, memory, kernels, Some(blas), 9, None, None, cache, rowWarps = Some(1))
          // Install timings for two available routes, including on devices that do not time integer tiles.
          products.useMeasurements(Seq(Products.Shape.of(transient) -> times), shared = true)
          assert(!cache.holds(transient.ptr))
          val x = memory.alloc(4L * inputs * cols)
          val y = memory.alloc(4L * inputs * rows)
          val data = Array.tabulate(inputs * cols)(i => i % cols match
            case 0 => 1f
            case 1 => (1 + (i / cols) % 3) / 1024f
            case _ => 0f)
          driver.upload(x, data, data.length)
          val unwritten = Array.fill(inputs * rows)(Float.NaN)
          def run(): Vector[Int] =
            driver.upload(y, unwritten, unwritten.length)
            products.matmul(x, inputs, Seq(transient -> y))
            val out = new Array[Float](inputs * rows)
            driver.download(y, out)
            out.iterator.map(floatToRawIntBits).toVector
          def fixed() = products.pass.during(StablePass.Prefill)(run())
          val integer = Vector.fill(inputs * rows)(floatToRawIntBits(0f))
          val half = Vector.tabulate(inputs * rows)(i => floatToRawIntBits(data((i / rows) * cols + 1)))
          assertEquals(run(), integer)
          assertEquals(fixed(), integer)
          // An ordinary repeated batch selects cuBLAS and writes this unpinned weight.
          assertEquals(products.repeating(4)(run()), half)
          assert(cache.holds(transient.ptr))
          assertEquals(run(), half)
          assertEquals(products.pass.during(StablePass.Decode)(run()), integer)
          assertEquals(run(), half)
          intercept[IllegalStateException] {
            products.pass.during(StablePass.Prefill) {
              val bits = run()
              val changed = bits.indices.filter(i => bits(i) != integer(i))
              assert(changed.isEmpty, changed.headOption.map { i =>
                f"fixed prefill followed transient residency: ${changed.size} changed, first $i got 0x${bits(i)}%08x expected 0x${integer(i)}%08x"
              }.getOrElse(""))
              throw IllegalStateException("leave the pass")
            }
          }
          assertEquals(run(), half)
          assert(cache.place(x, ring, _ => true).isDefined)
          assert(!cache.holds(transient.ptr))
          assertEquals(fixed(), integer)
          assertEquals(run(), integer)
        finally
          kernels.unload()
          memory.release()
      }
    }
  }
