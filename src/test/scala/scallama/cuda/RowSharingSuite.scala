package scallama.cuda

import scallama.gguf.GgmlType

/** How many warps share a weight row: the default, what is tried, and what a measurement keeps,
  * on a card that its power limit throttles at work and on one that it does not.
  */
class RowSharingSuite extends munit.FunSuite:
  import RowSharing.*
  import RowSharingSuite.times

  private def measure(candidates: Candidates, throttled: Boolean, time: (Way, Int) => Double): Chosen =
    choose(candidates, throttled, times(time))

  test("wide batches use the full matrix height, keeping load trials to the short inputs") {
    val candidates = Candidates(Seq(1), Seq(1, 2, 4, 8), batchGrid = true)
    val short = measure(candidates, throttled = false, (way, n) =>
      assert(n <= 8)
      if way == Way.Tiles(2) then 1.0 else 2.0)
    assertEquals(short.way(4), Way.Tiles(2))
    def plan(n: Int, height: Long, least: Int = 1) = RowProducts.wideTiles(n, height, 128, least)
    assertEquals(plan(4, 1024, 2), Way.Tiles(8) -> 8)
    assertEquals(plan(4, 16384, 2), Way.Tiles(2) -> 8)
    assertEquals(plan(8, 248320, 4), Way.Tiles(4) -> 8)
    assertEquals(plan(24, 2048), Way.Tiles(4) -> 8)
    assertEquals(plan(24, 12288), Way.Tiles(1) -> 16)
    assertEquals(plan(65535, Int.MaxValue.toLong * 3), Way.Tiles(1) -> 16)
  }

  test("a row is taken in one step by as many warps as it has work for") {
    assertEquals(onePass(GgmlType.Q4_K, 1024), 1)
    assertEquals(onePass(GgmlType.Q4_K, 5120), 5)
    assertEquals(onePass(GgmlType.Q5_K, 5120), 5)
    assertEquals(onePass(GgmlType.Q4_K, 3840), 4)
    assertEquals(onePass(GgmlType.Q6_K, 5120), 10)
    assertEquals(onePass(GgmlType.Q8_0, 1024), 2)
    assertEquals(onePass(GgmlType.MXFP4, 2880), 3)
    assertEquals(onePass(GgmlType.Q4_0, 3072), 3)
    assertEquals(onePass(GgmlType.Q2_0, 3072), 3)
    for tpe <- KernelRows.AddedFormats do assertEquals(onePass(tpe, 4096), 4, clues(tpe))
    assertEquals(onePass(GgmlType.Q4_K, 17408), MostWarps)
  }

  test("what is tried goes up to one step and no further") {
    assertEquals(candidates(GgmlType.Q4_K, 1024), Seq(1))
    assertEquals(candidates(GgmlType.Q4_K, 5120), Seq(1, 2, 4, 5))
    assertEquals(candidates(GgmlType.Q6_K, 5120), Seq(1, 2, 4, 8, 10))
    assertEquals(candidates(GgmlType.Q4_K, 17408), Seq(1, 2, 4, 8, 16))
  }

  test("a way that was tried at work takes the place of its number of input rows and of those that go as it does") {
    val chosen = Chosen.all(2)
    assertEquals(chosen.withWay(3, Way.Tiles(4)).written, "2 2 t4 2 2 2 2 2 eights eights")
    // Five to eight input rows go as eight do, and more than eight are another choice.
    assertEquals(chosen.withWay(8, Way.Tiles(8)).written, "2 2 2 2 t8 t8 t8 t8 eights eights")
    assertEquals(AtWork.toSeq, Seq(2, 3, 4, 8))
  }

  test("a choice is kept by format, width and the rows of the matrices, so models with other matrices of a width do not share it") {
    assertEquals(kept(GgmlType.Q4_K, 2048, 1024), "row warps Q4_K 2048, 1024 rows")
    assertNotEquals(kept(GgmlType.Q4_K, 2048, 1024), kept(GgmlType.Q4_K, 2048, 2560))
    assertNotEquals(kept(GgmlType.Q4_K, 2048, 1024), kept(GgmlType.Q6_K, 2048, 1024))
  }

  test("a way is said as it is read") {
    assertEquals(Seq(Way.Rows(1), Way.Rows(5), Way.Tiles(1), Way.Tiles(8)).map(_.said), Seq("1 warp to a row", "5 warps to a row", "tiles of 1 warp", "tiles of 8 warps"))
  }

  test("a stack of weight rows is said, written and read back, for several input rows only") {
    assertEquals(Seq(Way.Stacked(1, 4), Way.Stacked(2, 2)).map(_.said), Seq("1 warp to 4 rows", "2 warps to 2 rows"))
    val chosen = Chosen.all(1).withWay(4, Way.Stacked(1, 4))
    assertEquals(chosen.written, "1 1 1 s4x1 1 1 1 1 eights eights")
    assertEquals(Chosen.read(chosen.written).map(_.written), Some(chosen.written))
    assertEquals(Chosen.read("s4x1 1 1 1 1 1 1 1 eights eights"), None)
    assertEquals(Way.read("s3x1"), None)
    // A plan with a stack is taken only where the stacked kernels were compiled.
    assertEquals(Candidates(Seq(1, 2), Seq.empty, stacks = Seq(2, 4)).read(chosen.written).map(_.written), Some(chosen.written))
    assertEquals(Candidates(Seq(1, 2), Seq.empty).read(chosen.written), None)
  }

  test("a throttled device can still compare rows and tiles at four and eight inputs") {
    val candidates = Candidates(Seq(1, 2, 4, 8), Seq(4, 8), compareWhenThrottled = true)
    def select(winner: Way) = measure(candidates, true, (way, _) => if way == winner then 1.0 else 2.0)
    assertEquals(select(Way.Rows(1)).way(4), Way.Rows(1))
    assertEquals(select(Way.Rows(2)).way(5), Way.Rows(2))
    assertEquals(select(Way.Rows(1)).way(8), Way.Rows(1))
    assertEquals(select(Way.Rows(1)).way(16), Way.InEights)
    assertEquals(select(Way.Rows(4)).way(4), Way.Rows(1))
    assertEquals(select(Way.Tiles(4)).way(4), Way.Tiles(4))
    assertEquals(select(Way.Tiles(8)).way(8), Way.Tiles(8))
  }

  test("on a card that is not throttled the stacks are measured for several input rows beside the warps to a row") {
    val candidates = Candidates(Seq(1, 2, 4), Seq.empty, stacks = Seq(2, 4))
    assertEquals(candidates.ways(1), rows(1, 2, 4))
    assertEquals(candidates.ways(2), rows(1, 2, 4) ++ Seq(Way.Stacked(1, 2), Way.Stacked(2, 2), Way.Stacked(1, 4), Way.Stacked(2, 4)))
    val chosen = measure(candidates, false, {
      case (Way.Stacked(1, 4), inputs) => 1.0 + inputs
      case (_, inputs)                 => 2.0 + inputs
    })
    assertEquals(chosen.way(1), Way.Rows(1))
    assert((2 to 8).forall(chosen.way(_) == Way.Stacked(1, 4)))
    // A throttled card keeps its presets: no stacks.
    val throttled = measure(candidates, true, { case (Way.Stacked(_, _), _) => fail("no stacks on a throttled card"); case (_, inputs) => 2.0 + inputs })
    assert((1 to 8).forall(throttled.way(_) == Way.Rows(1)))
  }

  private def rows(warps: Int*): Seq[Way] = warps.map(Way.Rows(_))
  // More rows than eight, eight at a time: what holds where there are no tiles.
  private val inEights = Seq(Way.InEights, Way.InEights)

  test("the default takes a wide row in one step for one input row and with two warps for more") {
    assertEquals(byDefault(GgmlType.Q4_K, 5120).byInputs.toSeq, rows(5, 2, 2, 2, 2, 2, 2, 2) ++ inEights)
    assertEquals(byDefault(GgmlType.Q4_K, 17408).byInputs.toSeq, rows(8, 2, 2, 2, 2, 2, 2, 2) ++ inEights)
    assertEquals(byDefault(GgmlType.Q4_K, 1024).byInputs.toSeq, Seq.fill(8)(Way.Rows(1)) ++ inEights)
    assertEquals(byDefault(GgmlType.Q4_K, 5120).most, 8)
  }

  test("a measurement keeps the fastest for each number of input rows, the others take the next one up") {
    // Five warps are the fastest for one row, two for two to four, one for eight.
    val seconds = Map((1, 1) -> 10.0, (2, 1) -> 9.0, (5, 1) -> 8.0, (1, 2) -> 12.0, (2, 2) -> 11.0, (1, 3) -> 16.0, (2, 3) -> 13.0,
      (1, 4) -> 20.0, (2, 4) -> 15.0, (1, 8) -> 30.0, (2, 8) -> 31.0)
    val chosen = measure(Candidates(Seq(1, 2, 5), Seq.empty), true, { case (Way.Rows(warps), inputs) => seconds((warps, inputs)); case _ => fail("no tiles to try") })
    assertEquals(chosen.byInputs.toSeq, rows(2, 2, 2, 2, 1, 1, 1, 1) ++ inEights)
    assertEquals(chosen.way(3), Way.Rows(2))
    assertEquals(chosen.way(8), Way.Rows(1))
    assertEquals(chosen.way(40), Way.InEights)
    assertEquals(chosen.most, 8)
  }

  test("on a card that is throttled, no more than two warps are tried for one or several input rows, however fast more would be in a burst") {
    val tried  = scala.collection.mutable.Set.empty[(Way, Int)]
    val chosen = measure(Candidates(Seq(1, 2, 4, 8), Seq.empty), true, (way, inputs) => { tried += ((way, inputs)); way match { case Way.Rows(warps) => 1.0 / warps; case other => fail(s"unexpected $other") } })
    assertEquals(chosen.byInputs.toSeq, Seq.fill(8)(Way.Rows(2)) ++ inEights)
    assert(tried.forall { case (Way.Rows(warps), _) => warps <= 2; case _ => false })
  }

  test("both singleton layouts respect the cap, and stable arithmetic keeps its original field") {
    val choices = Candidates(Seq(1, 2, 4, 8), Seq.empty, groupLimit = 4)
    assertEquals(choices.rulesSingleton, Seq(Way.Rows(1), Way.Groups(1), Way.Rows(2), Way.Groups(2)))
    assertEquals(choices.copy(stableSingleton = true).rulesSingleton, choices.singleton)
    for winner <- choices.rulesSingleton do
      assertEquals(measure(choices, true, (w, _) => if w == winner then 1.0 else 2.0).way(1), winner)
  }

  test("an old rules plan keeps every other row when its wide singleton needs a new burst") {
    val choices = Candidates(Seq(1, 2, 4, 5), Seq(1, 2))
    val old = choices.read("5 2 1 t2 t2 t2 t2 t2 t2 eights").get
    val timed = scala.collection.mutable.ArrayBuffer.empty[(Way, Int)]
    val plans = measureEach(choices, Seq(true, false), times((w, n) => {
      timed += ((w, n))
      if w == Way.Rows(1) then 1.0 else 2.0
    }), saved = Map(true -> old, false -> old))
    val repaired = plans(true)
    assertEquals(timed.toList, List(Way.Rows(1) -> 1, Way.Rows(2) -> 1))
    assertEquals(plans(false).written, old.written)
    assertEquals(repaired.written, "1 2 1 t2 t2 t2 t2 t2 t2 eights")
    assertEquals(choices.rulesFrom(repaired, fail("already in the rules")).written, repaired.written)
    assertEquals(old.way(1), Way.Rows(5))
  }

  test("both float variants see the same matrix heights when the order reverses") {
    val weights = Seq(100, 300, 400, 200, 100).map(n => CudaBackend.DevWeight(DevPtr.Null, GgmlType.F16, n, 128))
    val sample = RowProducts.floatWeights(weights)
    val visits = Seq(false, true, true, false, false, true, true, false).map(way => way -> Seq.fill(sample.launches)(sample.next().rows))
    val expected = Seq.fill(4)(Seq(100, 100, 300, 400)).flatten
    for way <- Seq(false, true) do assertEquals(visits.filter(_._1 == way).flatMap(_._2), expected)
  }

  test("the same scatter keeps the preferred row and eight-row launches across starts") {
    val candidates = Candidates(Seq(1, 2), Seq(1))
    for delta <- Seq(-2, 2) do
      val plans = measureEach(candidates, Seq(true, false), (ways, n) => ways.map { way =>
        val cost = if n > 8 then 100.0 * (n / 8) + delta else if way == Way.Rows(1) then 100.0 else 100.0 + delta
        Trials.Timing(way, cost, 3.0)
      })
      assertEquals(plans(false).written, Chosen.all(1).written)
      assertEquals(plans(true).way(1), Way.Rows(1))
  }

  test("different heights of float matrices do not become scatter between runs") {
    val weights = Seq.fill(4)(100) ++ Seq.fill(4)(400)
    val sample = RowProducts.floatWeights(weights.map(n => CudaBackend.DevWeight(DevPtr.Null, GgmlType.F16, n, 128)))
    var clock = 0L
    val times = Trials.Timer(() => (), () => clock).compare(Seq(false, true), _ => ()) { way =>
      clock += Seq.fill(sample.launches)(sample.next().rows).sum * (if way then 1 else 2)
    }
    assert(Trials.preferred(times).way)
    assert(times.forall(_.scatter == 0.0))
  }

  test("a repeatable half percent lead without scatter wins the row trial") {
    val chosen = measure(Candidates(Seq(1, 2), Seq.empty), false, (way, _) => if way == Way.Rows(1) then 1.005 else 1.0)
    assertEquals(chosen.way(1), Way.Rows(2))
  }

  test("of two that are as fast, the one with fewer warps is kept") {
    val chosen = choose(Candidates(Seq(1, 4, 8), Seq.empty), false, (ways, _) =>
      ways.map(w => Trials.Timing(w, if w == Way.Rows(1) then 2.0 else if w == Way.Rows(4) then 1.005 else 1.0, 0.004)))
    assertEquals(chosen.byInputs.toSeq, Seq.fill(8)(Way.Rows(4)) ++ inEights)
  }

  test("on a card that is throttled, a product goes to tiles from four input rows on where there are tiles, however fast a warp to a row is in a burst") {
    val tried = scala.collection.mutable.Set.empty[(Way, Int)]
    // In this burst a warp to a row is always the fastest; of the tiles, those of four warps.
    def seconds(way: Way, inputs: Int) =
      tried += ((way, inputs))
      way match
        case Way.Rows(warps)  => 1.0 + 0.1 * warps
        case Way.Tiles(warps) => 5.0 - 0.25 * warps
        case other            => fail(s"unexpected $other")
    val chosen = measure(Candidates(Seq(1, 2), Seq(1, 2, 4)), true, seconds)
    // More rows than eight go in the tiles of eight, sixteen or thirty-two to a launch, and are not timed.
    assertEquals(chosen.byInputs.toSeq, rows(1, 1, 1) ++ Seq.fill(7)(Way.Tiles(4)))
    assertEquals(chosen.most, 32)
    // Tiles are timed against each other only, and not below four rows.
    assert(tried.forall { case (Way.Tiles(_), inputs) => inputs >= TilesFrom && inputs <= 8; case (Way.Rows(_), inputs) => inputs < TilesFrom; case _ => false })
    // A row with one block of 256 columns has one warp's work in a tile, a wide one eight.
    assertEquals(tileCandidates(256), Seq(1))
    assertEquals(tileCandidates(1024), Seq(1, 2, 4))
    assertEquals(tileCandidates(5120), Seq(1, 2, 4, 8))
  }

  test("on a card that is not throttled, everything is timed against everything and the fastest kept") {
    val tried = scala.collection.mutable.Set.empty[(Way, Int)]
    // A row gains from warps whatever the input rows and costs as much again for each of
    // them; a tile costs the same for any number of rows.
    def seconds(way: Way, inputs: Int) =
      tried += ((way, inputs))
      way match
        case Way.Rows(warps)  => inputs * (1.0 + 1.0 / warps)
        case Way.Tiles(warps) => 5.5 - 0.25 * warps
        case other            => fail(s"unexpected $other")
    val chosen = measure(Candidates(Seq(1, 2, 4), Seq(1, 2, 4)), false, seconds)
    assertEquals(chosen.byInputs.toSeq, rows(4, 4, 4) ++ Seq.fill(7)(Way.Tiles(4)))
    // Four warps on a row for eight input rows and a tile for two were tried; a tile for one
    // row was not, which reads the weights more slowly and saves nothing.
    assert(tried.contains((Way.Rows(4), 8)) && tried.contains((Way.Tiles(1), 2)))
    assert(!tried.exists { case (Way.Tiles(_), inputs) => inputs == 1; case _ => false })
    // Where a warp to a row stays ahead, as on the wide matrices of a large model, it stays:
    // here a launch of tiles costs 3 for every eight input rows it has.
    val ahead = measure(Candidates(Seq(1, 2), Seq(1, 2, 4)), false, { case (Way.Rows(warps), inputs) => 1.0 + 0.1 * inputs + 0.01 * warps; case (_, inputs) => 3.0 * ((inputs + 7) / 8) })
    assertEquals(ahead.byInputs.toSeq, Seq.fill(8)(Way.Rows(1)) ++ inEights)
  }

  test("on a card that is not throttled, more rows than eight go in one launch of tiles where that is faster than eight at a time") {
    // Eight rows take 2 by rows whatever the warps; a launch of tiles takes 3 for up to
    // sixteen rows and 9 for up to thirty-two. Sixteen by rows would be two launches of
    // eight, 4, and thirty-two four, 8: tiles for sixteen, eight at a time beyond.
    def seconds(way: Way, inputs: Int) = way match
      case Way.Tiles(warps) => (if inputs <= 16 then 3.0 else 9.0) - 0.1 * warps
      case _                => 2.0
    val chosen = measure(Candidates(Seq(1, 2), Seq(1, 2)), false, seconds)
    assertEquals(chosen.byInputs.toSeq, Seq.fill(8)(Way.Rows(1)) ++ Seq(Way.Tiles(2), Way.InEights))
    assertEquals((chosen.way(9), chosen.way(16), chosen.way(17), chosen.way(32)), (Way.Tiles(2), Way.Tiles(2), Way.InEights, Way.InEights))
    assertEquals(chosen.most, 16)
    assertEquals(chosen.described, "1 warp to a row (tiles of 2 warps from 9 input rows, eight at a time from 17 input rows)")
    // Tiles for thirty-two alone would leave seventeen rows nowhere to go in one launch: not taken.
    assertEquals(Chosen(IArray.from(Seq.fill(8)(Way.Rows(1)) ++ Seq(Way.InEights, Way.Tiles(2)))).most, 8)
  }

  test("a choice is read back as it was written, and what is not one is not read") {
    val chosen = Chosen(IArray.from(rows(10, 8, 2, 2) ++ Seq(Way.Tiles(4), Way.Tiles(4), Way.Tiles(8), Way.Tiles(8), Way.Tiles(8), Way.InEights)))
    assertEquals(chosen.written, "10 8 2 2 t4 t4 t8 t8 t8 eights")
    assertEquals(Chosen.read(chosen.written).map(_.byInputs.toSeq), Some(chosen.byInputs.toSeq))
    assertEquals(Chosen.read("5 5 2"), None)
    // What an earlier build kept, for one to eight rows only, is measured again.
    assertEquals(Chosen.read("10 8 2 2 t4 t4 t8 t8"), None)
    assertEquals(Chosen.read("5 5 2 2 2 2 2 40 eights eights"), None)
    assertEquals(Chosen.read("5 5 2 2 2 2 2 t3 eights eights"), None)
    assertEquals(Chosen.read("five"), None)
  }

  test("without tiles even a one-warp Q6_K width measures both singleton layouts") {
    val narrow = candidates(GgmlType.Q6_K, 256)
    assertEquals(narrow, Seq(1))
    val choices = Candidates(narrow, Seq.empty, groupLimit = MostWarps)
    assert(choices.hasChoice)
    assert(!Candidates(narrow, Seq.empty).hasChoice)
    for throttled <- Seq(false, true); winner <- Seq(Way.Rows(1), Way.Groups(1)) do
      val tried = scala.collection.mutable.ArrayBuffer.empty[(Way, Int)]
      val chosen = measure(choices, throttled, (way, inputs) => {
        tried += ((way, inputs))
        if way == winner then 1.0 else 2.0
      })
      assertEquals(chosen.way(1), winner)
      assertEquals(tried.collect { case (w, 1) => w }.toList, List(Way.Rows(1), Way.Groups(1)))
      assert(tried.forall((way, n) => n == 1 || way == Way.Rows(1)))
      assertEquals(chosen.most, Kernels.MaxRowsPerPass)
  }

  test("each singleton layout competes at the physical warp counts it supports") {
    val wide = candidates(GgmlType.Q6_K, 15360)
    val choices = Candidates(wide, Seq(1, 2), rowLimit = 12, groupLimit = 16)
    val tried = scala.collection.mutable.ArrayBuffer.empty[(Way, Int)]
    val chosen = measure(choices, throttled = false, (way, n) => {
      tried += ((way, n))
      if way == Way.Groups(16) then 1.0 else 2.0
    })
    val common = Seq(1, 2, 4, 8, 12)
    assertEquals(tried.collect { case (w, 1) => w }.toSeq, common.flatMap(n => Seq(Way.Rows(n), Way.Groups(n))) :+ Way.Groups(16))
    assert(!tried.exists { case (Way.Groups(_), n) => n != 1; case _ => false })
    assertEquals(chosen.way(1), Way.Groups(16))
    assert(choices.ways(1).contains(Way.Rows(12)))
    assertEquals(Candidates(wide, Seq.empty, rowLimit = 16, groupLimit = 12).singleton.last, Way.Rows(16))
    assertEquals(measure(choices, throttled = false, (_, _) => 1.0).way(1), Way.Rows(1))
  }

  test("singleton group plans round-trip and numeric plans and warp overrides keep the distributed layout") {
    val ordinary = Chosen.all(4)
    val groups   = ordinary.withWay(1, Way.Groups(4))
    val choices  = Candidates(Seq(1, 2, 4), Seq.empty, groupLimit = 4)
    assertEquals(groups.written, "g4 4 4 4 4 4 4 4 eights eights")
    assertEquals(groups.described, "4 warps to a row, one group per lane (4 from 2 input rows, eight at a time from 9 input rows)")
    assertEquals(choices.read(groups.written).map(_.written), Some(groups.written))
    assertEquals(choices.read(ordinary.written).map(_.way(1)), Some(Way.Rows(4)))
    assertEquals(choices.ways(1).find(_.said == "4 warps to a row"), Some(Way.Rows(4)))
    assertEquals(choices.ways(1).find(_.said == Way.Groups(4).said), Some(Way.Groups(4)))
    assertEquals(choices.ways(2), rows(1, 2, 4))
    assertEquals(byDefault(GgmlType.Q6_K, 15360).way(1), Way.Rows(8))
    assertEquals(Candidates(Seq(1, 2, 4), Seq.empty).read(groups.written), None)
    assertEquals(choices.copy(groupLimit = 2).read(groups.written), None)
    for token <- Seq("g0", "g17", "g", "gg4") do assertEquals(Way.read(token), None)
    for slot <- 1 until groups.byInputs.length do
      val misplaced = ordinary.written.split(' ').updated(slot, "g1").mkString(" ")
      assertEquals(Chosen.read(misplaced), None)
  }

  test("canonical Q4 singletons accept only row layouts, including under a saved tile override") {
    val canonical = Candidates(Seq(1, 2, 4), tiles = Seq(1, 2), groupLimit = 4, rowOnlySingleton = true)
    val numeric = Chosen.all(2)
    assertEquals(canonical.read(numeric.written).map(_.way(1)), Some(Way.Rows(2)))
    assertEquals(canonical.ways(1), Seq(1, 2, 4).flatMap(w => Seq(Way.Rows(w), Way.Groups(w))))
    assert(canonical.ways(2).contains(Way.Tiles(1)))
    assertEquals(canonical.read(numeric.withWay(1, Way.Tiles(1)).written), None)
    assertEquals(canonical.copy(groupLimit = 0).read(numeric.withWay(1, Way.Groups(1)).written), None)
  }

  test("a choice is said in words") {
    assertEquals(Chosen.all(1).described, "1 warp to a row (eight at a time from 9 input rows)")
    assertEquals(Chosen(IArray.from(rows(5, 5, 2, 2, 2, 2, 2, 2) ++ inEights)).described, "5 warps to a row (2 from 3 input rows, eight at a time from 9 input rows)")
    assertEquals(Chosen(IArray.from(rows(10, 8, 2, 2, 1, 1, 1, 1) ++ inEights)).described, "10 warps to a row (8 from 2 input rows, 2 from 3 input rows, 1 from 5 input rows, eight at a time from 9 input rows)")
    assertEquals(Chosen(IArray.from(rows(5, 2, 2, 2) ++ Seq.fill(6)(Way.Tiles(4)))).described, "5 warps to a row (2 from 2 input rows, tiles of 4 warps from 5 input rows)")
    assertEquals(Chosen(IArray.fill(10)(Way.Tiles(1))).described, "tiles of 1 warp")
  }

  test("a block of the grid holds eight warps where the rows are shared by few, one row where by many") {
    assertEquals(Seq(1, 2, 3, 4, 5, 8, 16).map(rowsOfBlock), Seq(8, 4, 2, 2, 1, 1, 1))
  }

  test("the tile trial keeps the whole launch grid for the feed-forward matrix at 48 SMs") {
    val stretch = 48 * (512L << 10)
    val bytes = GgmlType.Q4_K.byteSize(5120)
    val full = RowProducts.trial(17408, bytes, stretch, tiled = true)
    assertEquals(full.rows, 17408)
    assertEquals(full.launches, 2)
    assertEquals(RowProducts.trial(17408, bytes, stretch, tiled = false), RowProducts.Sample(8736, 4))
    assertEquals(RowProducts.trial(17408, bytes, 128 * (512L << 10), tiled = true), RowProducts.Sample(17408, 4))
  }

  test("tile trials retain partial blocks and bound the total work of very large projections") {
    val stretch = 48 * (512L << 10)
    val bytes = GgmlType.Q6_K.byteSize(5120)
    assertEquals(RowProducts.trial(777, bytes, stretch, tiled = true), RowProducts.Sample(777, 4))
    val output = RowProducts.trial(152064, bytes, stretch, tiled = true)
    assert(output.rows.toLong * bytes * output.launches <= 4 * stretch)
    assert(output.rows.toLong * bytes >= stretch)
    assertEquals(output.rows % 16, 0)
    assertEquals(RowProducts.trial(1, bytes, 1, tiled = true), RowProducts.Sample(1, 1))
  }

object RowSharingSuite:
  import RowSharing.*
  def times(time: (Way, Int) => Double): Trial =
    (ways, n) => ways.map(w => Trials.Timing(w, time(w, n)))
