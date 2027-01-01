package scallama.cuda

import java.lang.foreign.Arena
import java.lang.foreign.ValueLayout.JAVA_SHORT
import scallama.{CardSuite, Fixtures}
import scallama.backend.{Closing, Footprint, StablePass}
import scallama.cuda.Calibration.{Measured, Route, Sample}
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.{GgmlType, TensorInfo}
import scala.util.{Try, Using}

class ProductPassSuite extends CardSuite with DeviceBlocksFixture:
  private val rows = 64
  private val measured = Measured(Seq(Sample(Route.RowWise, rows, 0.6), Sample(Route.Float16, rows, 0.1)), Seq(rows -> None), decoding = 1)
  private val plans = Products.Plans(IArray(measured.plan(1), measured.plan(0.5), measured.plan(1.0 / 3), measured.plan(0.25)), measured.plan(0))
  private val inputs = 16
  private def card[A](run: (Driver, DeviceMemory, Kernels) => A): A =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try run(driver, memory, kernels)
      finally Closing.inOrder(() => kernels.unload(), () => memory.release())
    }

  private def library[A](driver: Driver)(run: Cublas => A): A =
    val available = Try(Cublas(driver)).toOption
    assume(available.nonEmpty, "needs cuBLAS")
    Using.resource(available.get)(run)

  test("G14-004 completed product batches do not retain every outgrown input operand") {
    assume(Fixtures.hasCuda, "needs CUDA to construct the product kernels")
    Using.resource(Driver()) { driver =>
      val blocks = new Blocks()
      val memory = DeviceMemory(blocks)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val cache = DecodedWeights(memory, () => false)
        val products = Products(driver, memory, kernels, None, 9, None, None, cache)
        // This only requests the operand. No kernel receives a fake device address.
        for n <- 16 to 64 do
          assert(products.halfInput(n, 256) != DevPtr.Null)
          blocks.synchronize()
        assert(blocks.live.size <= 2, clues(blocks.live.size))
      finally Closing.inOrder(() => kernels.unload(), () => memory.release())
    }
  }

  test("G14-013 a missed graph cannot publish a decoded weight for the rewalk") {
    card { (driver, memory, kernels) =>
      library(driver) { blas =>
        assume(!driver.profiling, "profiling bypasses graph prediction")
        assume(memory.free > Footprint.ScratchReserve + 160 * mib, "needs room for a decoded cache")
        val cols = 32
        val w = DevWeight(memory.alloc(cols * 4L), GgmlType.F32, 1, cols)
        driver.upload(w.ptr, Array.fill(cols)(1f), cols)
        val x = memory.alloc(inputs * cols * 4L)
        val xHalf = memory.alloc(inputs * cols * 2L)
        val y = memory.alloc(inputs * 4L)
        val dummy = memory.alloc(4L)
        driver.upload(x, Array.fill(inputs * cols)(1f), inputs * cols)
        kernels.convert(kernels.toHalf, x, xHalf, inputs.toLong * cols)
        val results = Seq(false, true).map { pinned =>
          val cache = DecodedWeights(memory, () => true)
          cache.expect(80 * mib)
          val (at, _) = cache.place(DevPtr(1L), cols * 2L, _ => true).get
          driver.zero(at, cols * 2L)
          // Both the pin and the first ring allocation use the known zero bytes.
          cache.pin(Option.when(pinned)(w.ptr -> (cols * 2L)).toSeq)
          val products = Products(driver, memory, kernels, Some(blas), 9, None, None, cache, only = Some(Route.Float16))
          val multiply = products.preparedHalf(inputs, w, y).get
          val ahead = driver.foreseenPasses.launched
          for position <- 0 until 4 do
            driver.withForesight(pinned, Seq(position), () => ()) {
              kernels.copyFloats.launch(1, 1, 32)(x, dummy, 1L)
            }
          assume(driver.foreseenPasses.launched > ahead, "needs a working CUDA graph")
          driver.withForesight(pinned, Seq(4), () => ())(multiply(xHalf))
          val out = new Array[Float](inputs)
          driver.download(y, out)
          assert(cache.giveBack())
          out.toVector
        }
        assertEquals(results, Seq.fill(2)(Vector.fill(inputs)(cols.toFloat)))
      }
    }
  }

  test("G14-021 an OOM after the eviction-space check leaves trials usable") {
    card { (driver, memory, kernels) =>
      assume(memory.free > 64 * mib, "needs free memory for the optional buffer to be attempted")
      val store = MeasureStore(FileStore(None), "known cache bound")
      store("more than the cache holds") = (8 * mib).toString
      val trials = Trials(driver, kernels, Some(store))
      var attempted = false
      val eviction = trials.elsewhere(1 * mib, _ =>
        attempted = true
        throw CudaError("memory taken after the snapshot", outOfMemory = true)
      )
      assert(attempted)
      assertEquals(eviction, None)
    }
  }

  test("a fixed prompt block keeps the single-use plan across transient residency and repeated batches") {
    val pass = ProductPass()
    def route(batches: Int, held: Boolean) = pass.plan(plans, batches, held).route(rows)
    val occupancy = Seq(false, true, false)
    assertEquals(occupancy.map(route(1, _)), Seq(Route.RowWise, Route.Float16, Route.RowWise))
    assertEquals(route(4, false), Route.Float16)
    pass.during(StablePass.Prefill) {
      assert(!pass.independentRows)
      for batches <- Seq(1, 4) do
        assertEquals(occupancy.map(route(batches, _)), Seq.fill(3)(Route.RowWise), "fixed prefill followed transient residency")
    }
  }

  test("the rows of a scored prompt go to the integer tiles whatever their number, and only while it is read") {
    card { (driver, memory, kernels) =>
      assume(kernels.laid.contains(GgmlType.Q8_0), "needs larger tiles for Q8_0")
      library(driver) { blas =>
        val products = Products(driver, memory, kernels, Some(blas), 9, None, None, DecodedWeights(memory, () => false))
        def routes(w: DevWeight) = Seq(1, 5, 57, 160, 1000).map(products.route(w, _))
        val packed = DevWeight(DevPtr.Null, GgmlType.Q8_0, 2048, 10752)
        val before = routes(packed)
        assertEquals(before.head, Route.RowWise)
        assertEquals(products.pass.during(StablePass.Alike)(routes(packed)), Seq.fill(5)(Route.Laid))
        // A format without such tiles goes as it always does.
        val floats = packed.copy(tpe = GgmlType.BF16)
        assertEquals(products.pass.during(StablePass.Alike)(routes(floats)), routes(floats))
        assertEquals(routes(packed), before)
      }
    }
  }

  test("inputs without a bound stay out of half precision, whatever way is asked for") {
    card { (driver, memory, kernels) =>
      library(driver) { blas =>
        for only <- None +: Route.values.toSeq.map(Some(_)) do
          val products = Products(driver, memory, kernels, Some(blas), 9, None, None, DecodedWeights(memory, () => false), only)
          for tpe <- Seq(GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q4_0, GgmlType.BF16, GgmlType.F16); n <- Seq(1, 5, 57, 160, 1000) do
            val route = products.route(DevWeight(DevPtr.Null, tpe, 2048, 10752, uncapped = true), n)
            assert(!route.usesHalfInput, clues(only, tpe, n, route))
      }
    }
  }

  test("a float16 matrix that changes nothing gives inputs beyond half precision back to the bit") {
    assume(Fixtures.hasCuda, "needs CUDA")
    val width = 64
    val ones  = Arena.ofAuto().allocate(width * width * 2L, 64)
    for i <- 0 until width do ones.setAtIndex(JAVA_SHORT, i * (width + 1L), java.lang.Float.floatToFloat16(1f))
    Using.resource(CudaBackend()) { gpu =>
      val same = gpu.uncapped(gpu.weight(TensorInfo("same", IArray(width, width), GgmlType.F16, ones)))
      for n <- Seq(1, 2, 3, 4, 7, 8, 16, 32, 33, 64, 200) do
        val states     = Array.tabulate(n * width)(i => if i % 5 == 0 then 100000f + i else 1.0001f * i)
        val (from, to) = (gpu.alloc(states.length), gpu.alloc(states.length))
        gpu.write(from, states, states.length)
        gpu.matmul(from, n)(same -> to)
        val seen = new Array[Float](states.length)
        gpu.read(to, 0, seen)
        assertEquals(seen.toSeq, states.toSeq, s"$n rows")
    }
  }

  test("fixed prefill preserves the device plan's distinct winners at different widths") {
    val sizes = Seq(32, 64)
    val timings = Measured(Seq(Sample(Route.Tiled, 32, 0.2), Sample(Route.Float16, 32, 0.1),
      Sample(Route.Tiled, 64, 0.9), Sample(Route.Float16, 64, 0.1)), sizes.map(_ -> None), decoding = 0.4)
    val shape = Products.Plans(IArray(timings.plan(1)), timings.plan(0))
    val pass = ProductPass()
    pass.during(StablePass.Prefill) {
      for held <- Seq(false, true) do
        assertEquals(sizes.map(pass.plan(shape, 1, held).route), Seq(Route.Tiled, Route.Float16))
    }
  }

  test("nested prefill and decode restore the enclosing pass and ordinary routing on failure") {
    val pass = ProductPass()
    def held = pass.plan(plans, 1, held = true).route(rows)
    def leave() = throw IllegalStateException("leave the pass")
    intercept[IllegalStateException] {
      pass.during(StablePass.Prefill) {
        intercept[IllegalStateException] {
          pass.during(StablePass.Decode) {
            assert(pass.independentRows)
            pass.during(StablePass.Prefill) {
              assert(!pass.independentRows)
              assertEquals(held, Route.RowWise)
            }
            assert(pass.independentRows)
            leave()
          }
        }
        assert(!pass.independentRows)
        assertEquals(held, Route.RowWise)
        leave()
      }
    }
    assert(!pass.independentRows)
    assertEquals(held, Route.Float16)
  }
