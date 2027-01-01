package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, loop}
import scallama.backend.{Activation, Backend, CpuBackend, ExpertGating, ExpertRouting, Footprint, Routes, Routing}
import scallama.cpu.{ExpertKernel, ExpertSplit}
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.model.{BigHeaders, DeviceNeeds, ModelConfig, Transformer}

class LightningExpertsSuite extends CardSuite:
  // Several backends, each of which compiles its kernels on a machine that never ran them.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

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
      val all = Array.fill(copies)(input).flatten
      if copies > 1 then
        // The slice length is divisible by three. Distinguish its successor
        // even if just one of the buffer offsets restarts at zero.
        all(all.length - input.length) = 3f
        all(all.length - input.length + late) = 1f
      val x = Fixtures.upload(b, all)
      val y = Fixtures.upload(b, Array.fill(copies * input.length)(Float.NaN))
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

  test("the processor's Q5_0 up and Q8_0 down Lightning experts agree with sums in Double") {
    Using.resource(Arena.ofShared()) { arena =>
      val up = ExpertFixture.quantized("ffn_up_exps.weight", IArray(count, hidden, dim), GgmlType.Q5_0, 31, arena)
      val down = ExpertFixture.quantized("ffn_down_exps.weight", IArray(count, dim, hidden), GgmlType.Q8_0, 47, arena)
      val selected = Seq(0, 1, 2, 3, 4, 6)
      Using.resource(CpuBackend()) { cpu =>
        val f = cpu.squaredExperts(up, down, bias, used, policy)
        val router = cpu.weight(routing)
        val x = Fixtures.upload(cpu, input)
        val y = Fixtures.upload(cpu, Array.fill(rows * dim)(Float.NaN))
        cpu.prefetch(0L)
        cpu.expertPass(false)(f(x, router, rows, y))
        val actual = new Array[Float](rows * dim)
        cpu.read(y, 0, actual)
        val upValues = Dequant.all(up)
        val downValues = Dequant.all(down)
        for row <- 0 until rows do
          def score(e: Int) = 1.0 / (1.0 + Math.exp(-scores(row * count + e).toDouble))
          val denominator = selected.map(score).sum + Routing.ShareEps
          val expected = new Array[Double](dim)
          val scale = new Array[Double](dim)
          for e <- selected do
            val share = score(e) / denominator * policy.scale
            val inner = Array.tabulate(hidden) { h =>
              val dot = (0 until dim).foldLeft(0.0) { (sum, i) =>
                sum + upValues((e * hidden + h) * dim + i).toDouble * input(row * dim + i).toDouble
              }
              val positive = Math.max(0.0, dot)
              positive * positive
            }
            for j <- 0 until dim do
              val term = (0 until hidden).foldLeft(0.0) { (sum, k) =>
                sum + downValues((e * dim + j) * hidden + k).toDouble * inner(k)
              } * share
              expected(j) += term
              scale(j) += Math.abs(term)
          for j <- 0 until dim do
            val tolerance = Math.max(1e-6, scale(j) * 1e-4)
            assertEqualsDouble(actual(row * dim + j).toDouble, expected(j), tolerance, clues(row, j))
      }
    }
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

  for downType <- Seq(GgmlType.Q5_0, GgmlType.Q8_0) do
    test(s"resident and split Lightning experts with Q5_0 up and $downType down agree with the processor"):
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(Arena.ofShared()) { arena =>
        val up = ExpertFixture.quantized("ffn_up_exps.weight", IArray(count, hidden, dim), GgmlType.Q5_0, 31, arena)
        val down = ExpertFixture.quantized("ffn_down_exps.weight", IArray(count, dim, hidden), downType, 47, arena)
        val bytes = (DeviceNeeds.onDevice(up) + DeviceNeeds.onDevice(down)) / count
        // Keep the input and its router coordinate exact when the card rounds to signed bytes.
        val values = input.map(x => if Math.abs(x) > 1f then Math.copySign(127f, x) else x)
        def run(b: Backend): Array[Float] =
          val f = b.squaredExperts(up, down, bias, used, policy)
          val router = b.weight(routing)
          val x = Fixtures.upload(b, values)
          val y = Fixtures.upload(b, Array.fill(values.length)(Float.NaN))
          b.prefetch(0L)
          b.expertPass(false)(f(x, router, rows, y))
          b.readArray(y, 0, values.length)
        val expected = Using.resource(CpuBackend())(run)
        for capacity <- Seq(count, 2) do
          val way = if capacity == count then "" else "float"
          Using.resource(CudaBackend(expertCacheBytes = Some(bytes * capacity), expertsBy = Some(way))) { gpu =>
            val actual = run(gpu)
            val use = gpu.expertCache.get
            assertEquals(use.cachedBytes, bytes * capacity)
            if capacity < count then
              assertEquals(use.residentUses, rows.toLong * capacity)
              assertEquals(use.cpuUses, rows.toLong * (used - capacity))
            else assertEquals(use.cpuUses, 0L)
            for (got, want) <- actual.grouped(dim).zip(expected.grouped(dim)) do
              assert(want.exists(_ != 0f) && want.forall(_.isFinite) && got.forall(_.isFinite))
              val error = Fixtures.relativeError(got, want)
              assert(error < 0.02, clues(downType, capacity, error))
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

  test("ungated experts rewrite Q5_1 down matrices to Q8_0 on the card and plan the largest layer stage"):
    Using.resource(Arena.ofShared()) { arena =>
      val (w, h) = (256, 288)
      val up = ExpertFixture.quantized("ffn_up_exps.weight", IArray(count, h, w), GgmlType.Q4_K, 41, arena)
      val down = ExpertFixture.quantized("ffn_down_exps.weight", IArray(count, w, h), GgmlType.Q5_1, 42, arena)
      val set = DevExperts(0, up, up, down, used, ungated = true, uncapped = true)
      val rewritten = set.rewritten.getOrElse(fail("expected DownRewrite for Q5_1"))
      assert(rewritten.onCard)
      assertEquals(set.down.tpe, GgmlType.Q8_0)
      val upBytes = GgmlType.Q4_K.byteSize(w.toLong * h)
      val q51Bytes = GgmlType.Q5_1.byteSize(w.toLong * h)
      val q80Bytes = GgmlType.Q8_0.byteSize(w.toLong * h)
      assertEquals(set.upAt, 0L)
      assertEquals(set.downAt, upBytes)
      assertEquals(set.sentBytes, upBytes + q51Bytes)
      assertEquals(set.slotBytes, upBytes + q80Bytes)
      val slot = arena.allocate(set.slotBytes)
      set.copyTo(2, 0L, slot.asSlice(0L, upBytes - 3))
      set.copyTo(2, upBytes - 3, slot.asSlice(upBytes - 3, q51Bytes + 3))
      assertEquals(slot.asSlice(0L, upBytes).mismatch(up.data.asSlice(2L * upBytes, upBytes)), -1L)
      assertEquals(slot.asSlice(upBytes, q51Bytes).mismatch(down.data.asSlice(2L * q51Bytes, q51Bytes)), -1L)
      val x = Fixtures.randomVector(w, 43, 0.25f)
      val weights = Fixtures.f32Tensor("ffn_gate_inp.weight", count, w, Fixtures.randomVector(count * w, 44, 0.25f))
      val cpu = Using.resource(CpuBackend()) { b =>
        val f = b.squaredExperts(up, down, bias, used, policy)
        val out = new Array[Float](w)
        f(x, b.weight(weights), 1, out)
        out
      }
      val routerOut = new Array[Float](count)
      Using.resource(CpuBackend())(b => b.matmul(x, 1)(b.weight(weights) -> routerOut))
      val routes = Routing.select(routerOut, 1, count, used, policy, Some(IArray.unsafeFromArray(Dequant.all(bias))))
      val hostOut = new Array[Float](w)
      Using.resource(ExpertKernel(set.onHost, 1, used, threads = 1)) { k =>
        k.layer(set.onHost, x, 1, routes, Activation.Relu, hostOut)
      }
      assert(Fixtures.relativeError(hostOut, cpu) < 1e-5, clues(Fixtures.relativeError(hostOut, cpu)))
    }
    BigHeaders.open("super3") { file =>
      val fp = DeviceNeeds(file, None, ModelConfig.fromGguf(file), Transformer.DefaultBatch, 32768, _ * 2L)
      val stage = fp.recurrent.get.reserve - Footprint.ScratchReserve
      assertEquals(stage, 512L * (GgmlType.Q4_K.byteSize(2688L * 1024) + GgmlType.Q8_0.byteSize(1024L * 2688)))
    }
    BigHeaders.open("ultra3") { file =>
      val fp = DeviceNeeds(file, None, ModelConfig.fromGguf(file), Transformer.DefaultBatch, 32768, _ * 2L)
      val stage = fp.recurrent.get.reserve - Footprint.ScratchReserve
      assertEquals(stage, 512L * (GgmlType.Q4_K.byteSize(5120L * 2048) + GgmlType.Q6_K.byteSize(2048L * 5120)))
    }

  test("ungated experts with rewritten Q5_1 down matrices agree with the processor on CUDA"):
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (w, h, n) = (256, 288, 12)
      val up = ExpertFixture.quantized("ffn_up_exps.weight", IArray(count, h, w), GgmlType.Q4_K, 51, arena)
      val down = ExpertFixture.quantized("ffn_down_exps.weight", IArray(count, w, h), GgmlType.Q5_1, 52, arena)
      val router = Fixtures.f32Tensor("ffn_gate_inp.weight", count, w, Fixtures.randomVector(count * w, 53, 0.25f))
      val x = Fixtures.randomVector(n * w, 54, 0.25f)
      def runOn(b: Backend): Array[Float] =
        val f = b.squaredExperts(up, down, bias, used, policy)
        val in = Fixtures.upload(b, x)
        val out = Fixtures.upload(b, Array.fill(n * w)(Float.NaN))
        b.prefetch(0L)
        b.expertPass(false)(f(in, b.weight(router), n, out))
        val y = new Array[Float](n * w)
        b.read(out, 0, y)
        y
      val expected = Using.resource(CpuBackend())(runOn)
      val slotBytes = DevExperts(0, up, up, down, used, ungated = true, uncapped = true).slotBytes
      for (exact, capacity, way) <- Seq((true, count, None), (true, 0, None), (false, count, None), (false, 2, Some("float"))) do
        Using.resource(CudaBackend(exact = exact, expertCacheBytes = Some(slotBytes * capacity), expertsBy = way.orElse(Some("")))) { gpu =>
          val actual = runOn(gpu)
          val err = Fixtures.relativeError(actual, expected)
          assert(err < (if exact then 1e-2 else 5e-2), clues(exact, capacity, way, err))
        }
    }
