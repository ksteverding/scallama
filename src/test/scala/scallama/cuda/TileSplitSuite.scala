package scallama.cuda

import java.lang.foreign.Arena
import scala.collection.mutable
import scala.util.Using
import scallama.{CardSuite, dot, ExpertFixture, Fixtures}
import scallama.gguf.{Dequant, GgmlType}

class TileSplitSuite extends CardSuite:
  override def byTheClock = true

  override val cardLimit = scala.concurrent.duration.Duration(3, "min")
  import TileSplit.TileParts

  test("the tiles left over on a card's blocks go in parts, whole tiles of weight rows for all inputs") {
    // 6,656 weight rows by 1,024 inputs on 128 multiprocessors: 416 tiles, 32 more than three waves.
    val deal = TileSplit.of(across = 52, down = 8, slots = 128, parts = 4)
    assertEquals(deal, Some(TileParts(wide = 48, narrow = 4, down = 8, parts = 4)))
    assertEquals(deal.map(_.count), Some(32))
    assertEquals(deal.map(_.blocks), Some(128))
    assertEquals(deal.map(_.partialBytes), Some(32L * 3 * 128 * 128 * 4))
    // 728 inputs are six tiles: 56 tiles are left, which ten tiles of weight rows hold.
    assertEquals(TileSplit.of(52, 6, 128, 2), Some(TileParts(42, 10, 6, 2)))
    // Fewer tiles than blocks: all of them go in parts.
    assertEquals(TileSplit.of(52, 1, 128, 2), Some(TileParts(0, 52, 1, 2)))
    // Nothing is left over, and one part is no deal.
    assertEquals(TileSplit.of(32, 8, 128, 4), None)
    assertEquals(TileSplit.of(52, 8, 128, 1), None)
  }

  test("a deal leaves the grid whole waves and no tile out") {
    for across <- 1 to 160; down <- 1 to 8; slots <- Seq(20, 48, 80, 128, 170); parts <- 2 to TileSplit.MostParts do
      val left = across * down % slots
      TileSplit.of(across, down, slots, parts) match
        case None => assertEquals(left, 0, clues(across, down, slots))
        case Some(deal) =>
          assertEquals(deal.wide + deal.narrow, across, clues(across, down, slots))
          assert(deal.wide >= 0 && deal.narrow > 0 && deal.down == down && deal.parts == parts, clues(deal))
          // The tiles in parts hold what was left over, with less than a tile of weight rows more.
          assert(deal.count >= left && deal.count - left < down, clues(deal, left))
  }

  test("the longest part is what the kernel's stretches of an even number of steps come to") {
    for steps <- 4 to 320 by 2; parts <- 2 to TileSplit.MostParts.min(steps / 2) do
      val bounds = (0 to parts).map(part => 2 * ((steps / 2) * part / parts))
      assertEquals(bounds.head -> bounds.last, 0 -> steps)
      assertEquals(TileSplit.longest(steps, parts), bounds.sliding(2).map(pair => pair(1) - pair(0)).max, clues(steps, parts))
  }

  test("only deals reckoned faster than the grid are worth timing, the likeliest first") {
    // The down product of a model of 6,656 by 19,968 on an RTX 4090: four parts measured best (0.82 of the grid).
    val down = TileSplit.candidates(across = 52, down = 8, steps = 156, slots = 128)
    assertEquals(down.size, 2)
    assertEquals(down.head, TileParts(48, 4, 8, 4))
    // Its gate and up products leave 96 of 1,248 tiles: no deal was faster there.
    assertEquals(TileSplit.candidates(156, 8, 52, 128), Seq.empty)
    // No tiles left over; and columns too few for two parts.
    assertEquals(TileSplit.candidates(32, 8, 52, 128), Seq.empty)
    assertEquals(TileSplit.candidates(52, 8, 2, 128), Seq.empty)
    // The same product on the 48 multiprocessors of an RTX A4000 is eight waves and two thirds: left to the grid.
    assertEquals(TileSplit.candidates(52, 8, 156, 48), Seq.empty)
  }

  test("the deals of a format ask once how many blocks its kernel holds") {
    val queries = mutable.ArrayBuffer.empty[GgmlType]
    val slots = TileSplit.slots(48) { tpe =>
      queries += tpe
      if tpe == GgmlType.Q4_K then 2 else 1
    }
    assert(queries.isEmpty)
    for _ <- 1 to 3 do
      assertEquals(slots(GgmlType.Q4_K), 96)
      assertEquals(slots(GgmlType.Q5_K), 48)
    assertEquals(queries.toList, List(GgmlType.Q4_K, GgmlType.Q5_K))
  }

  test("only trials that launch tiles of 128 inputs can choose a deal") {
    val w = CudaBackend.DevWeight(DevPtr.Null, GgmlType.Q4_K, 2048, 4096)
    val laid = Kernels.Laid(Kernels.LaidInputs, -1)
    for most <- Seq(192, 96, 128, 160, 256) do
      val saved = MeasureStore(FileStore(None), "card")
      val active = mutable.Map.empty[Int, Option[Int]]
      val timed = mutable.Set.empty[Int]
      var clock = 0L
      TileSplit.choose(w, most, 128, laid, Some(saved), savedProduct = false, Trials.Timer(() => (), () => clock))(active.update, n => Some(() => {
        timed += n
        clock += (if active(Kernels.blocks(n, 128)).isEmpty then 200L else 100L)
      }), () => ())
      for down <- 1 to Kernels.blocks(most, 128) do
        val n = most.min(down * 128)
        val eligible = laid.forRows(n)._2 == 128
        assertEquals(timed(n), eligible, clues(n))
        assertEquals(active.contains(down), eligible, clues(n))
        assertEquals(saved(TileSplit.kept(w, down)), active.get(down).flatten.map(_.toString), clues(n))
  }

  test("report timings cannot change a saved product's grid or deal, even with a missing entry") {
    val w = CudaBackend.DevWeight(DevPtr.Null, GgmlType.Q4_K, 2048, 4096)
    val saved = MeasureStore(FileStore(None), "card")
    val grid = TileSplit.kept(w, 1)
    val split = TileSplit.kept(w, 2)
    saved(grid) = "0"
    val active = mutable.Map.empty[Int, Option[Int]]
    def trial(store: MeasureStore, known: Boolean): Unit =
      var clock = 0L
      TileSplit.choose(w, 256, 128, Kernels.Laid(Kernels.LaidInputs, -1), Some(store), known, Trials.Timer(() => (), () => clock))(
        active.update, n => Some(() => clock += (if active(n / 128).isEmpty == (n == 128) then 200L else 100L)), () => ())
    trial(saved, true)
    assertEquals(saved(grid), Some("0"))
    assertEquals(saved(split), None)
    assert(active.isEmpty)
    saved(split) = "2"
    // Even a different product maximum can share both deal keys.
    trial(saved, false)
    assertEquals(saved(grid), Some("0"))
    assertEquals(saved(split), Some("2"))
    assert(active.isEmpty)
    val fresh = MeasureStore(FileStore(None), "card")
    trial(fresh, false)
    assert(active(1).nonEmpty)
    assertEquals(fresh(grid), active(1).map(_.toString))
    assertEquals(active(2), None)
    assertEquals(fresh(split), Some("0"))
  }

  test("a deal short of the required saving cannot mask one that qualifies") {
    val w = CudaBackend.DevWeight(DevPtr.Null, GgmlType.Q4_K, 2048, 4096)
    val parts = TileSplit.candidates(16, 1, 32, 128).map(_.parts)
    assertEquals(parts.size, 2)
    val active = mutable.Map.empty[Int, Option[Int]]
    val close = Iterator(98L, 94L, 94L, 102L, 102L)
    var clock = 0L
    TileSplit.choose(w, 128, 128, Kernels.Laid(Kernels.LaidInputs, -1), None, false, Trials.Timer(() => (), () => clock))(
      active.update, _ => Some(() => clock += active(1).fold(100L)(p => if p == parts.head then close.next() else 95L)), () => ())
    assertEquals(active(1), Some(parts.last))
  }

  test("a clear lead over the grid cannot qualify another deal within the grid's scatter") {
    val w = CudaBackend.DevWeight(DevPtr.Null, GgmlType.Q4_K, 2048, 4096)
    val parts = TileSplit.candidates(16, 1, 32, 128).map(_.parts)
    val active = mutable.Map.empty[Int, Option[Int]]
    val noisy = Iterator(96L, 90L, 90L, 102L, 102L)
    var clock = 0L
    TileSplit.choose(w, 128, 128, Kernels.Laid(Kernels.LaidInputs, -1), None, false, Trials.Timer(() => (), () => clock))(
      active.update, _ => Some(() => clock += active(1).fold(100L)(p => if p == parts.head then noisy.next() else 95L)), () => ())
    assertEquals(active(1), Some(parts.last))
  }

  test("a product dealt in parts has the grid's sums, the same for a row wherever it stands, and the host's dots") {
    assume(Fixtures.hasCuda && Using.resource(Driver())(_.hasIntegerTensorCores), "needs a compile target with integer tensor cores")
    Using.resources(Arena.ofConfined(), CudaBackend(tiledMaxRows = Some(1024), largerTilesFrom = Some(0))) { (host, gpu) =>
      val (rows, cols, n) = (2560, 1024, 990) // eight tiles of inputs, the last short of a group
      val tensor = ExpertFixture.quantized("weight", IArray(rows, cols), GgmlType.Q4_K, 77, host)
      val w = gpu.weight(tensor)
      val deals = gpu.setup.products.deals
      deals.take(w, 8, Some(3))
      val deal = deals.deal(w, n, 128)
      assume(deal.exists(_.wide > 0), "this card's blocks divide the 160 tiles, or are more than they")
      // Every group peaks at 127 times a binary scale, so quantization preserves every input. Row 900 is row 3 again.
      val inputs = Array.tabulate(n * cols) { at =>
        val i = if at / cols == 900 then 3 * cols + at % cols else at
        val code = if i % 32 == 0 then 127 else (i * 19 + i / cols * 7) % 251 - 125
        Math.scalb(code.toFloat, i / 32 % 4 - 5)
      }
      val x = gpu.alloc(inputs.length)
      val out = gpu.alloc(n * rows)
      gpu.write(x, inputs, inputs.length)
      def product(parts: Option[Int]): (Array[Float], mutable.Map[String, Int]) =
        deals.take(w, 8, parts)
        gpu.write(out, Array.fill(n * rows)(Float.NaN), n * rows)
        val counts = mutable.Map.empty[String, Int]
        EncoderCounters.counting(counts)(gpu.matmul(x, n)(w -> out))
        val result = new Array[Float](n * rows)
        gpu.read(out, 0, result)
        result -> counts
      val (grid, plain) = product(None)
      val (dealt, counts) = product(Some(3))
      assertEquals(plain.getOrElse("tiled_q4_k_short", 0) -> plain.getOrElse("tiled_q4_k_parts", 0), 1 -> 0, clues(plain))
      assertEquals(Seq("tiled_q4_k_short", "tiled_q4_k_parts", "tiles_parts_sum").map(counts.getOrElse(_, 0)), Seq(1, 1, 1), clues(counts))
      // The weight rows that keep a block to a tile have the grid's bits; the others its sums, rounded elsewhere.
      val wide = deal.get.wide * 128
      for at <- dealt.indices if at % rows < wide do assertEquals(dealt(at), grid(at), clues(at / rows, at % rows))
      assert(Fixtures.relativeError(dealt, grid) < 1e-5, clues(Fixtures.relativeError(dealt, grid)))
      assert(dealt.indices.exists(at => dealt(at) != grid(at)), "the parts were added in the grid's own order")
      // A row has the same sums wherever it stands in the batch, and whenever it is multiplied.
      assertEquals(dealt.slice(900 * rows, 901 * rows).toSeq, dealt.slice(3 * rows, 4 * rows).toSeq)
      assertEquals(product(Some(3))(0).toSeq, dealt.toSeq)
      // Against the host's dots of the decoded weights, for a row of every tile of inputs.
      val weights = Dequant.all(tensor)
      for row <- 60 until n by 128 do
        val dots = Array.tabulate(rows)(r => dot(inputs, row * cols, weights, r * cols, cols).toFloat)
        val error = Fixtures.relativeError(dealt.slice(row * rows, (row + 1) * rows), dots)
        assert(error < 1e-5, clues(row, error))
    }
  }
