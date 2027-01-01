package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.Closing
import scala.util.Using

class EncoderActivationSuite extends CardSuite:
  /** The halves `out` holds, as floats. */
  private def halves(driver: Driver, out: DevPtr, elems: Int): Array[Float] =
    val words = new Array[Int]((elems + 1) / 2)
    driver.download(out, words)
    words.iterator.flatMap(word => Iterator(word & 0xffff, word >>> 16)).take(elems)
      .map(bits => java.lang.Float.float16ToFloat(bits.toShort)).toArray

  test("a finite activation beyond float16 range stays finite when it is stored as a half") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val kernel = kernels.load("encoder.cu").kernel("encoder_activate_half")
        val elems = 32
        val up = memory.alloc(elems * 4L)
        val out = memory.alloc(elems * 2L)
        driver.upload(up, Array.fill(elems)(1.0e9f), elems)
        kernel.launch(Kernels.blocks(elems, 256), 1, 256)(up, DevPtr.Null, DevPtr.Null, DevPtr.Null, out, elems.toLong, elems, 3)
        val words = new Array[Int](elems / 2)
        driver.download(out, words)
        val halves = words.flatMap(word => Seq(word & 0xffff, word >>> 16)).map(bits => java.lang.Float.float16ToFloat(bits.toShort))
        assertEquals(halves.length, elems)
        halves.foreach(value => assert(java.lang.Float.isFinite(value) && math.abs(value) <= 65504f, value.toString))
        assert(halves.forall(_ == 65504f))
      finally Closing.inOrder(() => driver.synchronize(), () => kernels.unload(), () => memory.release())
    }
  }

  test("a negative overflow clamps and NaN stays NaN in the half activation") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val kernel = kernels.load("encoder.cu").kernel("encoder_activate_half")
        val elems = 8
        val up = memory.alloc(elems * 4L)
        val out = memory.alloc(elems * 2L)
        val values = Array(-1e9f, -2e6f, 1e9f, Float.NaN, -1f, 3f, -3f, 0f)
        driver.upload(up, values, elems)
        kernel.launch(Kernels.blocks(elems, 256), 1, 256)(up, DevPtr.Null, DevPtr.Null, DevPtr.Null, out, elems.toLong, elems, 3)
        val got = halves(driver, out, elems)
        assertEquals(got.length, elems)
        assertEquals(got(0), -65504f)
        assertEquals(got(1), -65504f)
        assertEquals(got(2), 65504f)
        assert(got(3).isNaN, got(3).toString)
        assertEquals(got.slice(4, 8).toSeq, Seq(-1f, 3f, -3f, 0f))
      finally Closing.inOrder(() => driver.synchronize(), () => kernels.unload(), () => memory.release())
    }
  }

  test("a gated half activation multiplies the gate and its bias before the clamp") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val kernel = kernels.load("encoder.cu").kernel("encoder_activate_half")
        val elems = 8
        val up = memory.alloc(elems * 4L)
        val gate = memory.alloc(elems * 4L)
        val gateBias = memory.alloc(elems * 4L)
        val out = memory.alloc(elems * 2L)
        driver.upload(up, Array(2f, -2f, 1e9f, Float.NaN, 3f, -3f, 2f, 1f), elems)
        driver.upload(gate, Array(-3f, -4f, -2f, 2f, 0.5f, 2f, 1f, -1f), elems)
        driver.upload(gateBias, Array(0f, 1f, 0f, 0f, 1.5f, 1f, -3f, 2f), elems)
        kernel.launch(Kernels.blocks(elems, 256), 1, 256)(up, DevPtr.Null, gate, gateBias, out, elems.toLong, elems, 3)
        val got = halves(driver, out, elems)
        assertEquals(got(0), -6f)
        assertEquals(got(1), 6f)
        assertEquals(got(2), -65504f)
        assert(got(3).isNaN, got(3).toString)
        assertEquals(got(4), 6f)
        assertEquals(got(5), -9f)
        assertEquals(got(6), -4f)
        assertEquals(got(7), 1f)
      finally Closing.inOrder(() => driver.synchronize(), () => kernels.unload(), () => memory.release())
    }
  }
