package scallama.cuda

import scallama.{CardSuite, Fixtures, SoftCard}
import scallama.backend.{Closing, Heads, KvLayout, Span}
import scala.util.Using

/** The kernel for batches in blocks of tiles of rows of one query head (`Attention.headBlock`)
  * computes, bit for bit, what it computes in its usual blocks: the sums of a row do not
  * depend on which rows and heads share its block. Held for blocks of 12 and of 4 tiles on a
  * short and on a long reach, without and with a window, on a cache in one piece and through
  * the table of a paged one. (Under a window that cuts, a block's chunks of positions begin
  * where its first row begins to see, and other rows to a block gave sums that differed by
  * 1e-5: such rows keep the usual blocks, or their rows with fewer heads to a block,
  * `Attention.fewerHeads`, which is held to the same bits here for heads that have it.)
  *
  * That the kernel is right is `BackendSuite`'s to hold, against the processor.
  */
class HeadBlocksSuite extends CardSuite:
  // The kernels may have to be compiled first.
  override val cardLimit = scala.concurrent.duration.Duration(2, "min")
  test("blocks of one head: where they exist") {
    def block(tiles: Int, wide: Boolean = false, most: Int = 12, rowTiles: Int = 64, heads: Int = 40, multiprocessors: Int = 48) =
      Attention.headBlock(tiles, wide, most, rowTiles, heads, multiprocessors)
    // 64 tiles of rows of 40 heads on 48 multiprocessors: six blocks of 12 a head, or sixteen of 4.
    assertEquals(block(12), Some(Attention.FusedBlock(1, 12)))
    assertEquals(block(4), Some(Attention.FusedBlock(1, 4)))
    // Not for wide heads, nor where a block of so many warps does not fit, the rows leave half of one empty,
    // the blocks would be fewer than two to a multiprocessor, or the last would be mostly empty. 0 is the usual block.
    assertEquals(block(0), None)
    assertEquals(block(12, wide = true), None)
    assertEquals(block(12, most = 11), None)
    assertEquals(block(4, most = 11), Some(Attention.FusedBlock(1, 4)))
    assertEquals(block(12, rowTiles = 6, heads = 400), None)
    assertEquals(block(12, heads = 8), None)
    assertEquals(block(4, heads = 8), Some(Attention.FusedBlock(1, 4)))
    assertEquals(block(12, multiprocessors = 144), None)
    assertEquals(block(12, rowTiles = 13, heads = 64), None)
    assertEquals(block(4, rowTiles = 13, heads = 64), None)
    assertEquals(block(12, rowTiles = 24, heads = 64), Some(Attention.FusedBlock(1, 12)))
  }

  test("the usual rows with fewer heads: four warps where the usual block has more and its tiles and the heads divide so") {
    import Attention.{FusedBlock, fewerHeads}
    // 32 heads on 2 key heads: eight of the sixteen to a block of one tile, then four.
    assertEquals(fewerHeads(FusedBlock(8, 1), group = 16, wide = false), Some(FusedBlock(4, 1)))
    assertEquals(fewerHeads(FusedBlock(4, 2), group = 4, wide = false), Some(FusedBlock(2, 2)))
    // Five heads to a key head do not halve; eight tiles of one head are more than four warps; four warps stay.
    assertEquals(fewerHeads(FusedBlock(5, 2), group = 5, wide = false), None)
    assertEquals(fewerHeads(FusedBlock(1, 8), group = 1, wide = false), None)
    assertEquals(fewerHeads(FusedBlock(4, 1), group = 4, wide = false), None)
    assertEquals(fewerHeads(FusedBlock(8, 1), group = 16, wide = true), None)
  }

  test("blocks of one head: for each number of positions the fastest shape that is clearly ahead of the usual") {
    import AttentionPlan.{Cell, HeadBlocks, Plan, Way}
    val kernel = Plan(AttentionPlan.ReachLadder.map(Cell(1024, _, Way.Kernel)))
    // Seconds by tiles and positions; the usual block takes 1.
    def found(gain: (Int, Int) => Double, mostReach: Int = 16384, plan: Plan = kernel) =
      val asked = Seq.newBuilder[Int]
      val clock = CalibrationSuite.Clock()
      val blocks = AttentionPlan.headBlocks(plan, 1024, mostReach, clock.timer) { (tiles, reach) =>
        asked += reach
        clock.launch(Some(if tiles == 0 then 1.0 else 1.0 / gain(tiles, reach)))
      }
      blocks -> asked.result().distinct
    // One card: 12 tiles ahead from 4,096 positions. Timed on the ladder up to 8,192, never beyond or below the rows.
    val fewer = AttentionPlan.FewerHeads
    val a4000 = found((tiles, reach) => if tiles == 4 || tiles == fewer then 0.98 else if reach >= 4096 then 1.10 else 0.96)
    assertEquals(a4000, Seq(HeadBlocks(1024, 0), HeadBlocks(4096, 12), HeadBlocks(8192, 12)) -> Seq(1024, 4096, 8192))
    val plan = kernel.copy(blocks = a4000(0))
    assertEquals(Seq(1, 1023, 1024, 4095, 4096, 8192, 1 << 20).map(plan.headTiles), Seq(0, 0, 0, 0, 12, 12, 12))
    // Another: 4 tiles ahead everywhere, 12 a little.
    val rtx4080 = found((tiles, _) => if tiles == 4 then 1.26 else if tiles == fewer then 1.0 else 1.04)(0)
    assertEquals(rtx4080, Seq(1024, 4096, 8192).map(HeadBlocks(_, 4)))
    assertEquals(kernel.copy(blocks = rtx4080).headTiles(1023), 0)
    // The usual rows with fewer heads are for rows under a window too: they are taken wherever no other shape is clearly faster than they are.
    assertEquals(found((tiles, _) => if tiles == 4 then 1.26 else if tiles == fewer then 1.22 else 1.04)(0), Seq(1024, 4096, 8192).map(HeadBlocks(_, fewer)))
    assertEquals(found((tiles, _) => if tiles == 4 then 1.26 else if tiles == fewer then 1.18 else 1.04)(0), Seq(1024, 4096, 8192).map(HeadBlocks(_, 4)))
    // Under a window that cuts only they differ from the usual block, and are kept where they are ahead.
    val windowed = found((tiles, _) => if tiles == AttentionPlan.FewerHeads then 1.22 else 1.0)(0)
    assertEquals(windowed, Seq(1024, 4096, 8192).map(HeadBlocks(_, AttentionPlan.FewerHeads)))
    assertEquals(Plan.read(kernel.copy(blocks = windowed).written), Some(kernel.copy(blocks = windowed)))
    assert(kernel.copy(blocks = windowed).described.endsWith("; the kernel from 1024 positions blocks of its usual rows and fewer heads"), kernel.copy(blocks = windowed).described)
    // Within the scatter of two timings: the usual blocks, and nothing to keep.
    assertEquals(found((_, _) => 1.04)(0), Nil)
    assertEquals(kernel.headTiles(1 << 20), 0)
    // A short cache is timed at its end.
    assertEquals(found((tiles, _) => if tiles == fewer then 1.0 else 1.10, mostReach = 2048), Seq(HeadBlocks(1024, 12), HeadBlocks(2048, 12)) -> Seq(1024, 2048))
    // Where the plan has another way for these rows, or the heads have no such blocks, nothing is timed.
    assertEquals(found((_, _) => 1.10, plan = Plan(AttentionPlan.ReachLadder.map(Cell(1024, _, Way.Products)))), Nil -> Seq.empty)
    val timed = Seq.newBuilder[Int]
    val clock = CalibrationSuite.Clock()
    assertEquals(AttentionPlan.headBlocks(kernel, 1024, 16384, clock.timer)((tiles, _) => { timed += tiles; clock.launch(Option.when(tiles == 0)(1.0)) }), Nil)
    assert(!timed.result().contains(0), "the usual block is not timed where there is no other")
    // Kept between runs with the ways, and said in the report.
    assertEquals(Plan.read(plan.written), Some(plan))
    assertEquals(Plan.read(kernel.written), Some(kernel))
    assert(plan.described.endsWith("; the kernel from 4096 positions blocks of 12 tiles of one head"), plan.described)
    for broken <- Seq("1:256:kernel,tiles:x:4", "1:256:kernel,tiles:4096", "1:256:kernel,tiles:4096:-1", "tiles:4096:12", "1:256:kernel,even:4096") do
      assertEquals(Plan.read(broken), None, broken)
  }

  test("blocks of 12 and of 4 tiles of one head give the bits of the usual blocks: short and long reach, a window, pages") {
    sameBits(heads = 40, kvHeads = 8)
  }

  test("the usual rows with fewer heads give the bits of the usual blocks, under a window that cuts too") {
    sameBits(heads = 32, kvHeads = 2)
  }

  /** The shapes of block these heads have on this card against the usual block, bit for bit. */
  private def sameBits(heads: Int, kvHeads: Int): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      assume(driver.hasAsyncCopies, "needs the kernel for batches")
      val memory  = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        // The software card has so few multiprocessors that half the rows fill them, and takes a minute for each pass.
        val (dim, rows, positions) = if SoftCard.present then (128, 512, 1088) else (128, 1024, 4160)
        val most = kernels.attendBatch(dim).kernel.maxBlockThreads / Kernels.Warp
        // The shapes these heads have on this card: 40 heads on 8 those of one head, 32 on 2 the usual rows with fewer heads.
        val usual = Attention.fusedBlock(wide = false, heads / kvHeads, most, rows / 16, heads, driver.multiprocessors)
        val shapes = AttentionPlan.Shapes.filter { tiles =>
          if tiles == AttentionPlan.FewerHeads then Attention.fewerHeads(usual, heads / kvHeads, wide = false).isDefined
          else Attention.headBlock(tiles, wide = false, most, rows / 16, heads, driver.multiprocessors).isDefined
        }
        assume(shapes.nonEmpty, "this card has no such blocks for these heads")
        assertEquals(shapes.contains(AttentionPlan.FewerHeads), kvHeads == 2, clues(usual))
        val width  = kvHeads * dim
        val caches = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = true)
        val layout = KvLayout.dense(positions, Seq(width))
        def upload(values: Array[Float]) =
          val ptr = memory.alloc(values.length * 4L)
          driver.upload(ptr, values, values.length)
          CudaBackend.DevBuf(ptr)
        // Numbers drawn once and read in three orders: drawing 13 million takes longer than the test should.
        val drawn = Fixtures.randomVector(1 << 20, 3)
        def numbers(n: Int, step: Int) = Array.tabulate(n)(i => drawn((i.toLong * step % drawn.length).toInt))
        val (k, v) = (upload(numbers(positions * width, 3)), upload(numbers(positions * width, 5)))
        val whole  = caches.allocate(layout)
        val paged  = caches.paged(layout)
        paged.paging.get.table.prepare(0, positions)
        for cache <- Seq(whole, paged) do caches.store(cache, 0, Span(0, positions, 0), k, v)
        val q   = upload(numbers(rows * heads * dim, 7))
        val out = upload(new Array[Float](rows * heads * dim))
        val store = MeasureStore(FileStore(None), "test device")
        // No window, one that cuts every batch but the first, and one that cuts the later ones only.
        for (window, among) <- Seq(Int.MaxValue, rows * 11 / 16, rows).zipWithIndex do
          val shape = Heads(heads, kvHeads, dim, window)
          def result(tiles: Int, cache: CudaBackend.DevKv, span: Span): Array[Float] =
            store(AttentionPlan.key(shape, positions, rows)) = s"$rows:$positions:kernel" + (if tiles != 0 then s",tiles:1:$tiles" else "")
            val by = Attention(driver, memory, kernels, false, None, 9, remembered = Some(store))
            by.calibrate(Seq(shape), positions, rows)
            assertEquals(by.plan(shape).map(_.headTiles(1)), Some(tiles))
            driver.zero(out.ptr, rows.toLong * heads * dim * 4)
            caches.attend(q, out, cache, 0, span, shape, (1 / Math.sqrt(dim)).toFloat, by, DevPtr.Null)
            driver.synchronize()
            val a = new Array[Float](span.n * heads * dim)
            driver.download(out.ptr, a)
            a
          // The first rows of a prompt, a later batch, rows that fill their blocks, and rows that keep the usual blocks.
          val late  = positions - rows - 64
          val spans = for span <- Seq(Span(0, rows, 0), Span(0, rows, late), Span(0, rows - 64, late + 28), Span(0, 200, positions - 260)); cache <- Seq(whole, paged) yield (span, cache)
          for (span, cache) <- SoftCard.spread(5, spans.drop(if SoftCard.present then among else 0)) do
            val usual = result(0, cache, span)
            assert(usual.forall(_.isFinite) && usual.count(_ != 0f) > usual.length / 2, clues(window, span))
            for tiles <- shapes do
              val shaped = result(tiles, cache, span)
              assert(java.util.Arrays.equals(usual, shaped), clues(tiles, window, span, cache.paging.isDefined, Fixtures.relativeError(shaped, usual)))
      finally Closing.inOrder(() => kernels.unload(), () => memory.release())
    }
