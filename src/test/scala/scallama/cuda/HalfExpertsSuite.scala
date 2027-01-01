package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scala.concurrent.duration.Duration
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, loop}
import scallama.backend.{Activation, CpuBackend, MeasureMode}
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.model.Architecture

/** The experts of a prompt's rows in float16 (`half_experts.cuh`), against products of the stored weights. */
class HalfExpertsSuite extends CardSuite:
  override val cardLimit = Duration(5, "min")
  // Weights and inputs are rounded to halves, each by up to 2^-11 of its value.
  private val rounded = 1e-3

  private def expected(w: TensorInfo, expert: Int, x: Array[Float], first: Int, n: Int): Array[Float] =
    val (rows, cols) = (w.shape(1), w.cols)
    val out  = new Array[Float](n * rows)
    val line = new Array[Float](cols)
    for r <- 0 until rows do
      Dequant.row(w, expert * rows + r, line, 0)
      loop(n) { i =>
        var sum = 0.0
        loop(cols)(c => sum += line(c).toDouble * x((first + i) * cols + c))
        out(i * rows + r) = sum.toFloat
      }
    out

  test("every tile multiplies its groups in each format, and a sum that leaves the range of halves is redone") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val formats = KernelRows.HalfFormats.keys.toSeq
    WideRows.withDevice(Architecture.Qwen4, mixture = formats) { gpu =>
      val (driver, kernels) = (gpu.setup.driver, gpu.setup.kernels)
      assume(driver.hasAsyncCopies, "needs compute capability 8.0")
      assertEquals(kernels.halfExperts.keySet, formats.toSet)
      val (rows, cols) = (256, 512)
      // Groups at the ends of every tile, one empty, and one before and one after the places asked for.
      val sizes  = Seq(3, 1, 16, 17, 32, 0, 33, 64, 65, 128, 100, 7)
      val firsts = sizes.scanLeft(0)(_ + _)
      val (lo, hi) = (firsts(1), firsts(sizes.length - 1))
      val slots  = firsts.last
      val x = Fixtures.randomVector(slots * cols, 71, 0.5f)
      // In one row of each group 64 columns add up to far more than a half holds and the next 64 take it away again.
      for (size, first) <- sizes.zip(firsts) if size > 0; c <- 0 until 128 do x((first + size - 1) * cols + c) = if c < 64 then 30000f else -30000f
      Using.resource(Arena.ofShared()) { arena =>
        for tpe <- formats do
          val w    = ExpertFixture.quantized("expert", IArray(sizes.length, rows, cols), tpe, 17, arena)
          val each = w.data.byteSize() / sizes.length
          val onCard = gpu.alloc((w.data.byteSize() / 4).toInt)
          driver.upload(onCard.ptr, w.data)
          import GroupedSlots.Group
          val table = arena.allocate(sizes.length * Group.Bytes, 8)
          for ((size, first), i) <- sizes.zip(firsts).zipWithIndex do
            table.set(ValueLayout.JAVA_LONG, i * Group.Bytes + Group.Base, (onCard.ptr + i * each).address)
            table.set(ValueLayout.JAVA_INT, i * Group.Bytes + Group.First, first)
            table.set(ValueLayout.JAVA_INT, i * Group.Bytes + Group.Count, size)
          val groups = gpu.alloc(sizes.length * Group.Words * 2)
          driver.upload(groups.ptr, table)
          val input = gpu.alloc(slots * cols)
          gpu.write(input, x, x.length)
          val halves = gpu.alloc(slots * cols / 2)
          kernels.convert(kernels.toHalf, input.ptr, halves.ptr, slots.toLong * cols)
          val out = gpu.alloc(slots * rows)
          val of  = kernels.halfExperts(tpe)
          for tile <- KernelRows.HalfTiles do
            gpu.write(out, Array.fill(slots * rows)(Float.NaN), slots * rows)
            of.byRows(tile).launch(rows / 128, sizes.length, 256)(groups.ptr, 0L, 0L, halves.ptr, out.ptr, out.ptr, rows, cols, rows / 128, 2, lo, hi)
            val found = new Array[Float](slots * rows)
            gpu.read(out, 0, found)
            for ((size, first), e) <- sizes.zip(firsts).zipWithIndex if size > 0 do
              val got = found.slice(first * rows, (first + size) * rows)
              if size >= 2 && size <= tile && first >= lo && first < hi then
                // The rows that overflow have sums a thousand times those of the others.
                val want = expected(w, e, x, first, size)
                val plain = (size - 1) * rows
                val error = Seq(got.take(plain) -> want.take(plain), got.drop(plain) -> want.drop(plain)).map(Fixtures.relativeError(_, _)).max
                assert(error < rounded, clues(tpe, tile, size, error))
              else assert(got.forall(_.isNaN), clues(tpe, tile, size))
      }
    }
  }

  test("the sample that chooses the tiles gives experts as uneven shares of the rows as a prompt does") {
    for (count, n, used) <- Seq((256, 1024, 8), (70, 280, 8), (4, 64, 2), (24, 96, 4)) do
      val ids = ExpertBatchTrials.falling(count, n, used)
      assert(ids.grouped(used).forall(row => row.distinct.length == used && row.forall(e => e >= 0 && e < count)), clues(count, n, used))
    val rows = ExpertBatchTrials.falling(256, 1024, 8).groupBy(identity).values.map(_.length).toSeq
    assert(rows.length > 180 && rows.length < 220 && rows.max > 150, clues(rows.length, rows.max))
  }

  test("a long pass goes a slice of its slots at a time, whatever the tile, and mixes them as the processor does") {
    assume(Fixtures.hasCuda, "requires CUDA")
    import GgmlType.*
    for (gateFormat, downFormat) <- Seq(Q4_K -> Q6_K, IQ4_XS -> Q5_K) do
      WideRows.withDevice(Architecture.Qwen4, stores = Seq(Q5_K), mixture = Seq(gateFormat, downFormat)) { gpu =>
        val s = gpu.setup
        assume(s.driver.hasAsyncCopies, "needs compute capability 8.0")
        val (count, used, dim, hidden) = (24, 4, 256, 256)
        Using.resources(CpuBackend(), Arena.ofShared()) { (cpu, arena) =>
          def matrix(format: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, hidden), format, seed, arena)
          val (gate, up, down) = (matrix(gateFormat, 61), matrix(gateFormat, 62), matrix(downFormat, 63))
          val router  = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
          val weights = gpu.weight(router)
          val set     = gpu.experts(gate, up, down, used)
          gpu.prefetch(0L)
          assert(s.kernels.usesFloat16(set))
          // The square of an input without a bound can be above the largest float16.
          assert(!s.kernels.usesFloat16(DevExperts(1, up, up, down, used, ungated = true, uncapped = true)))
          assert(s.kernels.usesFloat16(DevExperts(1, up, up, down, used, ungated = true)))
          val n = ExpertTiles.SliceSlots / used + 77
          // Two experts have most rows, the others a few.
          val input = Fixtures.randomVector(n * dim, 5)
          for i <- 0 until n; e <- 0 until count do input(i * dim + e) = (if e < 2 then 3f else 0f) + (if (i * 7 + e) % 11 == 0 then 1.5f else 0f) + e * 0.01f
          val expected = cpu.alloc(input.length)
          cpu.expertFfn(input, n, cpu.weight(router), cpu.experts(gate, up, down, used), used, Activation.Silu, expected)
          val (x, y) = (gpu.alloc(input.length), gpu.alloc(input.length))
          for tiles <- KernelRows.HalfPlans do
            val saved    = MeasureStore(FileStore(None), "test")
            val products = Products(s.driver, s.arena, s.kernels, s.blas, 9, None, None, s.decodedWeights, remembered = Some(saved))
            saved(products.expertBatches.keptAs(set, products.expertBatches.sampleCount(set))) = Seq.fill(5)(tiles.mkString("", "+", " halves")).mkString(",")
            products.expertBatches.calibrate(Seq(set), MeasureMode.AsKept, _ => false, _ => ())((_, _) => fail("did not read the saved plan"))
            val mix = ExpertFfn(s.driver, s.arena, s.kernels, products, s.expertStore, None)
            // Into another buffer in slices, and over the input at once.
            for out <- Seq(y, x) do
              gpu.write(x, input, input.length)
              mix(x.ptr, n, weights, set, used, Activation.Silu, out.ptr)
              val got = new Array[Float](input.length)
              gpu.read(out, 0, got)
              val error = Fixtures.relativeError(got, expected)
              assert(error < 2 * rounded, clues(gateFormat, downFormat, tiles, out == x, error)) // one product after another
        }
      }
  }
