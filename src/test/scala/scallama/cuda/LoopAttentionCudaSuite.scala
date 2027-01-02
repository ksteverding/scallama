package scallama.cuda

import scallama.{CardSuite, Fixtures, LoopAttentionChecks}
import scallama.LoopAttentionChecks.Reading
import scallama.backend.CpuBackend
import scala.collection.mutable
import scala.concurrent.duration.*
import scala.util.Using

/** The card's attention for a looped model with heads as Inkling 2 Mini has them, against the
  * processor's (`LoopAttentionChecks`): one row and a few by the kernel that leaves the
  * queries as they are, many rows on the tensor cores where the card has what that kernel
  * needs, and the plain kernel on float32 caches. Each reading says which kernel took it, so
  * that none of them is passed by. Skipped where there is no card.
  */
class LoopAttentionCudaSuite extends CardSuite:
  // The first run on a card compiles its kernels, and the processor reads up to 8,000 positions for 40 rows.
  override val cardLimit = 10.minutes

  /** The kernel a reading is to take, and how far from the processor's result it may be: float32 sums in another order, or queries in float16. */
  private def expected(reading: Reading, exact: Boolean, async: Boolean): (String, Double) =
    if exact then "loop_attend_f32" -> 2e-5
    else if reading.rows >= LoopAttention.TileRows && async then "loop_attend_tiles" -> 5e-3
    else "loop_attend_rows" -> 2e-5

  private lazy val wanted = Using.resource(CpuBackend()) { cpu =>
    (LoopAttentionChecks.readings ++ LoopAttentionChecks.sideBySide.flatMap(_._2)).distinct.map(r => r -> LoopAttentionChecks[cpu.type](cpu).attended(r)).toMap
  }

  for reading <- LoopAttentionChecks.readings; exact <- Seq(false, true) do
    test(s"${reading.name}, exact: $exact") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(exact = exact)) { gpu =>
        val launched = mutable.Map.empty[String, Int]
        val found    = EncoderCounters.counting(launched)(LoopAttentionChecks[gpu.type](gpu).attended(reading))
        val (kernel, tolerance) = expected(reading, exact, gpu.setup.driver.hasAsyncCopies)
        val error = Fixtures.relativeError(found, wanted(reading))
        println(f"${reading.name}, exact: $exact: $kernel, relative error $error%.3g")
        assertEquals(launched.keySet.filter(_.startsWith("loop_attend")).toSet, Set(kernel))
        assert(error < tolerance, f"relative error $error%.3g by $kernel")
      }
    }

  // Requests side by side: the few rows of each share one launch of the kernel for rows, a prompt's piece beside them keeps
  // the tiles, and every row has what the processor gives it when its request is read alone.
  for (name, side) <- LoopAttentionChecks.sideBySide; exact <- Seq(false, true) do
    test(s"$name, exact: $exact") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(exact = exact)) { gpu =>
        val launched = mutable.Map.empty[String, Int]
        val found    = EncoderCounters.counting(launched)(LoopAttentionChecks[gpu.type](gpu).attended(side))
        val large       = side.filter(_.rows >= LoopAttention.TileRows && !exact)
        val largeKernel = if gpu.setup.driver.hasAsyncCopies then "loop_attend_tiles" else "loop_attend_rows"
        val kernels     =
          if exact then Map("loop_attend_f32" -> side.size)
          else Map("loop_attend_runs" -> 1) ++ Option.when(large.nonEmpty)(largeKernel -> large.size)
        val error = Fixtures.relativeError(found, side.iterator.flatMap(wanted(_).iterator).toArray)
        println(f"$name, exact: $exact: ${kernels.keys.mkString(" and ")}, relative error $error%.3g")
        assertEquals(launched.filter((kernel, _) => kernel.startsWith("loop_attend")).toMap, kernels)
        assert(error < (if large.nonEmpty && gpu.setup.driver.hasAsyncCopies then 5e-3 else 2e-5), f"relative error $error%.3g")
      }
    }

  for reading <- LoopAttentionChecks.drafted; exact <- Seq(false, true) do
    test(s"${reading.name} read as plain steps do, to the last bit, exact: $exact") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(exact = exact)) { gpu =>
        val checks = LoopAttentionChecks[gpu.type](gpu)
        def bits(found: Array[Float]) = found.toSeq.map(java.lang.Float.floatToRawIntBits)
        assertEquals(bits(checks.attended(reading)), bits(checks.written(reading)))
      }
    }

  test("a few rows of a sequence have the slices of a row alone, on every card") {
    import scallama.backend.Span
    val shape = LoopAttentionChecks.drafted.head.shape
    for multiprocessors <- Seq(8, 34, 70, 128, 170); n <- 1 until LoopAttention.TileRows; pos0 <- Seq(0, 60, 125, 1019, 9000, 100000) do
      val made = LoopAttention.asWritten(Span(3, n, pos0), shape, multiprocessors)
      assertEquals(made.flatMap(s => s.first until s.first + s.n), (0 until n).toSeq)
      for stretch <- made; row <- stretch.first until stretch.first + stretch.n do
        assertEquals(LoopAttention.asWritten(Span(0, 1, pos0 + row), shape, multiprocessors).map(_.slices), Seq(stretch.slices), clues(multiprocessors, n, pos0, row))
  }

  test("the slices of a launch are what its constants in the kernel file allow") {
    def define(name: String) = s"#define $name (\\d+)".r.findFirstMatchIn(KernelCache.sourceOf(LoopAttention.File)).map(_.group(1).toInt)
    assertEquals(define("LOOP_ROW_WARPS"), Some(LoopAttention.RowWarps))
    assertEquals(define("LOOP_MOST_SLICES"), Some(LoopAttention.MostSlices))
    assertEquals(define("LOOP_CHUNK"), Some(LoopAttention.Chunk))
    assertEquals(define("LOOP_MAX_RUNS"), Some(LoopAttention.MaxRuns))
    for blocks <- Seq(1, 8, 16, 120, 5000); reach <- Seq(1, 63, 64, 1024, 19000, Int.MaxValue); multiprocessors <- Seq(8, 70, 170) do
      val slices = LoopAttention.rowSlices(blocks, reach, multiprocessors)
      assert(slices >= 1 && slices <= LoopAttention.MostSlices, clues(blocks, reach, multiprocessors, slices))
      assert(slices == 1 || blocks <= LoopAttention.Counters, clues(blocks, slices))
      assert(LoopAttention.tileSlices(blocks, reach, multiprocessors) == 1 || blocks <= LoopAttention.Counters, clues(blocks))
    // A context that grows token by token changes the shape of its launch a few times, not at every step.
    val shapes = (1 to 20000).map(LoopAttention.rowSlices(8, _, 70)).distinct
    assertEquals(shapes, Seq(1, 2, 4, 8, 16, 32, 35))
  }

  test("per-run slices match equal runs, give unequal long runs the card, stay Foresight-stable, and pack cleanly") {
    import scallama.backend.{RelativeHeads, Span}
    val (kvHeads, heads, headDim, sms) = (8, 24, 128, 70)
    // Equal lengths match rowSlices and stay within the 4-wave SM budget (4 * 70 / 8 = 35).
    for (count, pos, win) <- Seq((4, 18000, Int.MaxValue), (4, 1024, 1024), (8, 3700, Int.MaxValue), (4, 260, Int.MaxValue), (2, 1200, Int.MaxValue), (1, 0, Int.MaxValue)) do
      val spans = Seq.tabulate(count)(i => Span(i, 1, pos))
      val expected = LoopAttention.rowSlices(count * kvHeads, Math.min(pos + 1, win), sms)
      assertEquals(LoopAttention.runSlices(spans, win, kvHeads, heads, headDim, sms), IndexedSeq.fill(count)(expected), clues(count, pos, win))
    // Unequal lengths: short runs stay at 1 slice and leave the multiprocessors for the long run.
    val longAndThree = LoopAttention.runSlices(Seq(Span(0, 1, 18000), Span(1, 1, 200), Span(2, 1, 200), Span(3, 1, 200)), Int.MaxValue, kvHeads, heads, headDim, sms)
    assertEquals(longAndThree, IndexedSeq(31, 1, 1, 1))
    val longAndSeven = LoopAttention.runSlices(Span(0, 1, 18000) +: Seq.tabulate(7)(i => Span(i + 1, 1, 200)), Int.MaxValue, kvHeads, heads, headDim, sms)
    assertEquals(longAndSeven, IndexedSeq(26, 1, 1, 1, 1, 1, 1, 1))
    val longAndTail = LoopAttention.runSlices(Seq(Span(0, 1, 18000), Span(1, 15, 200)), Int.MaxValue, kvHeads, heads, headDim, sms)
    assertEquals(longAndTail, IndexedSeq(18, 1))
    // Foresight stability: growing a long run beside short ones changes slice counts only at power-of-two reaches.
    val transitions = (1 to 20000).map(p => LoopAttention.runSlices(Seq(Span(0, 1, p), Span(1, 1, 200), Span(2, 1, 200), Span(3, 1, 200)), Int.MaxValue, kvHeads, heads, headDim, sms)).distinct
    assert(transitions.size <= 10, clues(transitions))
    // Packing round-trips all 30 run slots across 1..MostSlices.
    val full = IndexedSeq.tabulate(LoopAttention.MaxRuns)(i => 1 + (i * 7) % LoopAttention.MostSlices)
    val words = LoopAttention.packSlices(full)
    val unpacked = IndexedSeq.tabulate(LoopAttention.MaxRuns) { r =>
      val word = words(r / 10)
      (((word >>> ((r % 10) * 6)) & 63L) + 1L).toInt
    }
    assertEquals(unpacked, full)
    // Counter and SlicedValues bounds hold even with tiny head budgets.
    val manyRows = Seq.tabulate(4)(i => Span(i, 1, 18000))
    val bounded = LoopAttention.runSlices(manyRows, Int.MaxValue, kvHeads = 64, heads = 128, headDim = 128, multiprocessors = 170)
    val slicedRows = manyRows.indices.filter(bounded(_) > 1).map(manyRows(_).n).sum
    val slicedWork = manyRows.indices.filter(bounded(_) > 1).map(i => manyRows(i).n.toLong * bounded(i)).sum
    assert(slicedRows > 0 && slicedRows * 64 <= LoopAttention.Counters, clues(bounded))
    // Few key heads on a card with many multiprocessors: no more slices than a word of the table holds.
    assertEquals(LoopAttention.runSlices(Seq(Span(0, 1, 1 << 20)), Int.MaxValue, kvHeads = 4, heads = 8, headDim = 64, multiprocessors = 170), IndexedSeq(LoopAttention.MostSlices))
    assert(slicedWork * 128 * (128 + 2) <= RelativeHeads.SlicedValues)
  }
