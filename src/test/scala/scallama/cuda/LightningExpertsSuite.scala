package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scala.util.Using
import scallama.{loop, Fixtures}
import scallama.backend.{Backend, CpuBackend, ExpertGating, ExpertRouting, Routes}
import scallama.cpu.{ExpertKernel, ExpertSplit}
import scallama.gguf.{GgmlType, TensorInfo}

class LightningExpertsSuite extends munit.FunSuite:
  // Several backends, each of which compiles its kernels on a machine that never ran them.
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")

  private val (count, used, dim, hidden) = (7, 6, 32, 64)
  private val policy = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 2.5f)
  private val bias = Fixtures.f32Tensor("exp_probs_b.bias", 1, count, Array(0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0f, 0.375f))
  // Expert 6 displaces 5 after sigmoid, despite having just half its first-row share.
  // At -20 the floor would dominate. At -48 even the additive guard matters.
  private val scores = Array(0f, 0f, 0f, 0f, 0f, 0f, -Math.log(3.0).toFloat) ++
    Array.fill(count)(-20f) ++ Array.fill(count)(-48f)
  private val rows = scores.length / count
  private val input = new Array[Float](rows * dim)
  input(0) = 32f
  input(16) = 10f
  input(dim) = -25f
  input(dim + 16) = -33f
  input(2 * dim) = 2f
  input(2 * dim + 16) = -4f
  // A row's own coordinate gives it its scores. No expert reads it.
  loop(rows)(r => input(r * dim + 8 + r) = 1f)
  private val late = 8 + rows // one more, for the row that a second slice begins with
  private val routing =
    val w = new Array[Float](count * dim)
    for r <- 0 until rows; e <- 0 until count do w(e * dim + 8 + r) = scores(r * count + e)
    w(6 * dim + late) = 2f - scores(6)
    Fixtures.f32Tensor("ffn_gate_inp.weight", count, dim, w)

  /** The two up rows take x[0] and -x[16]. Expert e sends their activations
    * to coordinates e and e+16. Unit scales and all other weights zero.
    */
  private final class Layer(arena: Arena):
    private def tensor(name: String, height: Int, width: Int)(entries: Int => Seq[(Int, Int, Int)]): TensorInfo =
      val data = arena.allocate(GgmlType.Q4_0.byteSize(count.toLong * height * width), 64)
      for e <- 0 until count; (row, col, weight) <- entries(e) do
        val offset = 18L * ((e * height + row) * (width / 32) + col / 32)
        data.set(ValueLayout.JAVA_BYTE, offset + 1, 0x3c.toByte)
        val _ = data.asSlice(offset + 2, 16).fill(0x88.toByte)
        val shift = if col % 32 == 0 then 0 else 4
        data.set(ValueLayout.JAVA_BYTE, offset + 2, (0x88 + (weight << shift)).toByte)
      TensorInfo(name, IArray(count, height, width), GgmlType.Q4_0, data)

    val up = tensor("ffn_up_exps.weight", hidden, dim)(_ => Seq((0, 0, 1), (48, 16, -1)))
    val down = tensor("ffn_down_exps.weight", dim, hidden)(e => Seq((e, 0, 1), (e + 16, 48, 1)))
    val bytes = 2L * dim * hidden / 32 * 18

    def run(b: Backend): Array[Float] = repeated(b, 1)

    def repeated(b: Backend, copies: Int): Array[Float] =
      val f = b.squaredExperts(up, down, bias, used, policy)
      val router = b.weight(routing)
      def put(a: Array[Float]): b.Buf =
        val buf = b.alloc(a.length)
        b.write(buf, a, a.length)
        buf
      val all = Array.fill(copies)(input).flatten
      if copies > 1 then
        // The slice length is divisible by three. Distinguish its successor
        // even if just one of the buffer offsets restarts at zero.
        all(all.length - input.length) = 3f
        all(all.length - input.length + late) = 1f
      val x = put(all)
      val y = put(Array.fill(copies * input.length)(Float.NaN))
      b.prefetch(0L)
      b.expertPass(false)(f(x, router, copies * rows, y))
      val out = new Array[Float](copies * input.length)
      b.read(y, 0, out)
      out

  private def expert(row: Int, e: Int): Array[Float] =
    val y = new Array[Float](dim)
    val a = Math.max(0f, input(row * dim))
    val b = Math.max(0f, -input(row * dim + 16))
    y(e) = a * a
    y(e + 16) = b * b
    y

  test("Lightning squares an uncapped ReLU and normalizes the uncorrected sigmoid scores with an additive guard"):
    Using.resource(Arena.ofShared()) { arena =>
      val actual = Using.resource(CpuBackend())(Layer(arena).run)
      val selected = Seq(0, 1, 2, 3, 4, 6)
      for row <- 0 until rows do
        def score(e: Int) = 1.0 / (1.0 + Math.exp(-scores(row * count + e).toDouble))
        val denominator = selected.map(score).sum + 1e-20
        val expected = new Array[Double](dim)
        for e <- selected do
          val values = expert(row, e)
          for j <- values.indices do expected(j) += values(j) * score(e) / denominator * 2.5
        for j <- expected.indices do
          assertEqualsDouble(actual(row * dim + j), expected(j), Math.max(1e-8, expected(j) * 1e-6), clues(row, j))
    }

  test("pinned and mapped Q4_0 misses preserve the uncapped products in cold slot order"):
    Using.resource(Arena.ofShared()) { arena =>
      val layer = Layer(arena)
      val set = DevExperts(0, layer.up, layer.up, layer.down, 2, ungated = true, uncapped = true)
      assertEquals(set.slotBytes, layer.bytes)
      assertEquals(set.downAt, layer.bytes / 2)
      val ids = Array(0, 6, 3, 6, 6, 1)
      val split = ExpertSplit(Routes(ids, Array.fill(ids.length)(0.25f)), rows, _ < 2)
      val expected = split.cold.flatMap(i => expert(i / 2, ids(i)))
      def check(): Unit =
        for batch <- Seq(1, rows) do
          Using.resource(ExpertKernel(set.onHost, batch, 2, threads = 1)) { kernel =>
            assertEquals(split.products(kernel, set.onHost, input).toSeq, expected.toSeq, clues(batch, set.isPinned))
          }
      check()
      set.pin(data => arena.allocate(data.byteSize(), 64).copyFrom(data))
      check()
    }

  test("resident, streamed and split Q4_0 experts agree with the processor"):
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val layer = Layer(arena)
      val expected = Using.resource(CpuBackend())(layer.run)
      for (exact, capacity, way) <- Seq((true, 0, None), (false, 0, None), (false, count, None), (false, count, Some("host")), (false, 2, Some("float"))) do
        Using.resource(CudaBackend(exact = exact, expertCacheBytes = Some(layer.bytes * capacity), expertsBy = way.orElse(Some("")))) { gpu =>
          val actual = layer.run(gpu)
          val use = gpu.expertCache.get
          assertEquals(use.cachedBytes, layer.bytes * capacity)
          if exact then assertEquals(use.streamedUses, rows.toLong * used)
          if !exact && capacity == 0 then assertEquals(use.cpuUses + use.streamedUses, rows.toLong * used)
          if capacity == 2 then
            assertEquals(use.residentUses, rows.toLong * capacity)
            assertEquals(use.cpuUses, rows.toLong * (used - capacity))
          for i <- actual.indices do
            // The fast products round their inputs to codes, once before each matrix.
            val part = if exact then 1e-6 else 0.02
            assertEqualsDouble(actual(i), expected(i), Math.max(1e-8, expected(i / dim * dim + i % 16).max(expected(i)) * part), clues(i, exact, capacity, way))
        }
    }

  test("a prompt's rows take the wider tiles, resident and beside the processor's share"):
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val layer = Layer(arena)
      val copies = 100
      val expected = Using.resource(CpuBackend())(layer.repeated(_, copies))
      for (products, capacity) <- Seq((None, count), (Some("larger-tiles"), count), (None, 2)) do
        Using.resource(CudaBackend(productsBy = products, expertCacheBytes = Some(layer.bytes * capacity), expertsBy = Some(if capacity == count then "" else "float"))) { gpu =>
          val actual = layer.repeated(gpu, copies)
          // The card chooses the experts itself only for the 64-row tiles.
          if products.isDefined then assertEquals(gpu.expertCache.get.chosen, copies.toLong * rows * used)
          for i <- actual.indices do
            val scale = expected(i / dim * dim + i % 16).max(expected(i))
            assertEqualsDouble(actual(i), expected(i), Math.max(1e-8, scale * 0.02), clues(i, products, capacity))
        }
    }

  test("a full slice and the following rows keep the same input, router and output offsets"):
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val layer = Layer(arena)
      val copies = ExpertTiles.SliceSlots / (used * rows) + 1
      val expected = Using.resource(CpuBackend())(layer.repeated(_, copies))
      Using.resource(CudaBackend(exact = true, expertCacheBytes = Some(layer.bytes * count), expertsBy = Some(""))) { gpu =>
        val actual = layer.repeated(gpu, copies)
        for i <- actual.indices do
          val want = expected(i)
          assertEqualsDouble(actual(i), want, Math.max(1e-8, want * 1e-6), clues(i, copies))
      }
    }
