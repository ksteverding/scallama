package scallama.cuda

import scallama.{CardSuite, Fixtures, SoftCard, loop}
import scallama.cuda.Cublas.Precision
import scala.util.{Try, Using}

class LibrarySpeedCudaSuite extends CardSuite:
  test("warm cuBLAS products with the default and bound workspaces") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assume(!SoftCard.present, SoftCard.Reason)
    Using.resource(Driver()) { driver =>
      val library = Try(Cublas(driver)).toOption
      assume(library.isDefined, "needs cuBLAS")
      val memory = DeviceMemory(driver)
      try Using.resources(library.get, Cublas(driver)) { (default, bound) =>
        bound.workspace(memory)
        println(s"${driver.deviceName.shown}, cuBLAS ${default.version}, warm median microseconds per product")
        for width <- Seq(8192, 4096, 512, 1) do compare(driver, default, bound, Precision.Half, width, 256)
        for rows <- Seq(64, 128, 256, 915, 1024) do compare(driver, default, bound, Precision.Single, 256, rows)
      }
      finally memory.release()
    }
  }

  private def compare(driver: Driver, default: Cublas, bound: Cublas, precision: Precision, m: Int, n: Int): Unit =
    driver.temporary { allocate =>
      val k = 2048
      // Ones give an exact answer regardless of the library's choice of reduction.
      val ones = if precision == Precision.Half then 0x3c003c00 else 0x3f800000
      def input(rows: Int): DevPtr =
        val bytes = rows * k * precision.bytes
        val data = allocate(bytes)
        driver.upload(data, Array.fill(bytes / 4)(ones))
        data
      val w = input(m)
      val x = input(n)
      val out = allocate(m.toLong * n * 4)
      def product(blas: Cublas): Unit = precision match
        case Precision.Half   => blas.halfMatmul(w, m, k, x, n, out)
        case Precision.Single => blas.floatMatmul(w, m, k, x, n, out)

      val result = new Array[Float](m * n)
      for blas <- Seq(default, bound) do
        driver.zero(out, result.length * 4L)
        product(blas)
        driver.download(out, result)
        assert(result.forall(_ == k.toFloat), clues(precision, n))

      val timer = Trials.Timer(driver.synchronize)
      timer.warm { product(default); product(bound) }
      val calls = 16
      def micros(blas: Cublas): Double =
        timer.seconds(loop(calls)(_ => product(blas)), runs = 1) * 1e6 / calls
      val pairs = Seq.fill(7)((micros(default), micros(bound)))
      def median(values: Seq[Double]) = values.sorted.apply(values.size / 2)
      val before = median(pairs.map(_._1))
      val after = median(pairs.map(_._2))
      println(f"$precision m=$m n=$n k=$k default=$before%.2f bound=$after%.2f bound/default=${after / before}%.3f")
    }
