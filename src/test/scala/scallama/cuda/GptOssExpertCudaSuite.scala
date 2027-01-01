package scallama.cuda

import java.lang.foreign.Arena
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures}
import scallama.backend.{Activation, Backend, CpuBackend, ExpertBias}
import scallama.gguf.GgmlType

class GptOssExpertCudaSuite extends CardSuite:
  override val cardLimit = 15.minutes
  test("biased non-square MXFP4 experts route, clamp and mix on resident, staged and split pools") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { host =>
      val (count, dim, hidden, used) = (4, 96, 160, 2)
      def mx(r: Int, c: Int, seed: Int) = ExpertFixture.quantized("expert", IArray(count, r, c), GgmlType.MXFP4, seed, host)
      val gate = mx(hidden, dim, 1)
      val up = mx(hidden, dim, 2)
      val down = mx(dim, hidden, 3)
      def bias(r: Int, c: Int, seed: Int) = Fixtures.f32Tensor("bias", r, c, Fixtures.randomVector(r * c, seed, 5f))
      val gains = ExpertBias(Fixtures.f32Tensor("route bias", 1, count, Array(1.5f, -0.7f, -1f, 0.5f)),
        bias(count, hidden, 17), bias(count, hidden, 18), bias(count, dim, 19))
      val slot = (gate.data.byteSize() + up.data.byteSize() + down.data.byteSize()) / count + 4L * (2 * hidden + dim)
      val router = Fixtures.f32Tensor("router", count, dim,
        Array.tabulate(count * dim)(i => if i % dim == i / dim then 7f else 0f))
      val gain = Fixtures.f32Tensor("norm", 1, dim, Array.fill(dim)(1f))
      val batches = Seq(1, 2, 3, 8, 17, 265).map { n =>
        val x = Fixtures.randomVector(n * dim, n)
        for t <- 0 until n; i <- 0 until count do x(t * dim + i) = if i == (t + n) % count then 1f else 0f
        x
      }
      def run(b: Backend) =
        val set = b.mappedExperts(gate, up, down, used, gains)
        val w = b.weight(router)
        val norm = b.weight(gain)
        b.prefetchAtLoad(0L)
        for x <- batches; residual <- Seq(false, true) yield
          val n = x.length / dim
          val buf = b.alloc(x.length)
          b.write(buf, x, x.length)
          if residual then b.expertBlock(buf, norm, n, dim, 1e-6f, b.alloc(x.length))(w, set, used, Activation.GptOss)
          else b.expertFfn(buf, n, w, set, used, Activation.GptOss, buf)
          val y = new Array[Float](x.length)
          b.read(buf, 0, y)
          y
      val ref = Using.resource(CpuBackend())(run)
      // Select the grouped resident kernel with a non-square expert
      // and biases even without the load-time trial of a full model.
      Using.resource(CudaBackend(productsBy = Some("larger-tiles"))) { b =>
        val result = run(b)
        if b.setup.kernels.groupedMx.isDefined then assert(b.expertCache.get.chosen >= 2L * used * 265)
        for (got, want) <- result.zip(ref) do assert(Fixtures.relativeError(got, want) < 0.03)
      }
      val modes = Seq((true, None, None), (true, None, Some(1)), (false, None, None),
        (false, Some("slots"), None), (false, Some("by-use"), None), (false, Some("upload"), Some(2)),
        (false, Some("float"), Some(2)), (false, Some("q8"), Some(2)), (false, Some("q8-32"), Some(2)), (false, Some("float"), Some(0)))
      for (exact, way, cap) <- modes do
        Using.resource(CudaBackend(exact = exact, expertsBy = way, expertCacheBytes = cap.map(_ * slot))) { b =>
          val result = run(b)
          for ((got, want), i) <- result.zip(ref).zipWithIndex do
            val err = Fixtures.relativeError(got, want)
            assert(err < (if exact then 3e-5 else 0.03), clues(exact, way, cap, i, err))
          if cap.contains(2) && way.exists(Set("float", "q8", "q8-32")) then
            val use = b.expertCache.get
            assert(use.residentUses > 0 && use.cpuUses > 0, clues(way, use))
        }
    }
  }
