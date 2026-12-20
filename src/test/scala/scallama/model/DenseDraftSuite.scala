package scallama.model

class DenseDraftSuite extends munit.FunSuite:
  test("split defaults search all logit rows and explicit bounds still apply") {
    val auto = scallama.EngineOptions()
    assertEquals(auto.splitDraftWidth, Transformer.MaxLogitRows - 1)
    assertEquals(auto.splitDraftConfidence, 0.0)
    assertEquals(auto.copy(draftLength = 3).splitDraftWidth, 3)
    assertEquals(auto.copy(draftMinConfidence = 0.9).splitDraftConfidence, 0.9)
    val fixed = auto.copy(chooseSplitDraftWidth = false, chooseSplitDraftConfidence = false)
    assertEquals(fixed.splitDraftWidth, fixed.draftLength)
    assertEquals(fixed.splitDraftConfidence, fixed.draftMinConfidence)
  }
  test("a wide streamed pass can pay after every intermediate width loses") {
    val price = DenseDraftCost(n => if n == 1 then 100 else if n < 9 then 100.0 * n else 160, alone = 80, step = 2)
    val gate = DenseDraftGate(price)
    assertEquals(gate.start(0, 1, greedy = true), 0)
    assertEquals(gate.start(0, 1, greedy = false), 0)
    (0 until 20).foreach(_ => (0 until 12).foreach(i => gate.checked(i, true)))
    assertEquals(gate.width(1 to 12), 12)
    val cutoff = price.threshold(12).get
    val k = price.best(12, cutoff, price.round)
    assertEqualsDouble(price.yieldAt(k, cutoff) * price.alone, price.round(k), 0.01)
    assert(price.copy(alone = 30).threshold(12).exists(_ > cutoff))
    assertEquals(price.copy(alone = 1).threshold(12), None)
    (0 until 1000).foreach(_ => gate.checked(0, false))
    assertEquals(gate.width(1 to 12), 0)
  }

  test("admission and a fresh gate compare the same delivered tokens with the unpaired singleton") {
    for (single, plain, verify, step, keep) <- Seq(
        (415.0, 415.0, 557.0, 29.0, true),
        (232.0, 200.0, 360.0, 8.0, false),
        (200.0, 200.0, 340.0, 10.0, false)) do
      val cost = DenseDraftCost(n => if n == 1 then single else verify, plain, step)
      val expected = cost.best(1, cost.agreement, cost.round)
      assertEquals(cost.round(expected) / cost.yieldAt(expected, cost.agreement) < cost.plain(cost.paired), keep)
      assertEquals(DenseDraftGate(cost).width(Seq(1)) != 0, keep)
  }

  test("observed target and proposal time override the load estimate") {
    val c = DenseDraftCost(n => 100 + n, 100, 1)
    val g = DenseDraftGate(c)
    (0 until 12).foreach(_ => (0 until 4).foreach(i => g.checked(i, true)))
    assertEquals(g.width(1 to 4), 4)
    g.verified(5, 2000)
    assertEquals(g.width(1 to 4), 3)
    (0 until 3).foreach(_ => g.proposed(2000))
    assertEquals(g.width(1 to 4), 0)
  }

  test("draft cost per proposal weights bursts by the number of steps they paid for") {
    val gate = DenseDraftGate(DenseDraftCost(_ => 100, 100, 1))
    (0 until 16).foreach(_ => (0 until 4).foreach(i => gate.checked(i, true)))
    (0 until 8).foreach(_ => gate.proposed(1))
    gate.proposed(161)
    assertEquals(gate.width(1 to 4), 4)
  }

  test("two initial misses still lead to trials across later output positions and burst places") {
    val cost = DenseDraftCost(n => 1e6 * (95 + 5 * n), 1e8, 1e6)
    val g = cost.gate(None)
    var pos = 1
    val widths = (0 until 12).map { i =>
      val k = g.start(7, pos, greedy = false)
      val accept = i >= 2
      if k > 0 then
        val kept = if accept then k else 0
        (0 until (if accept then k else 1)).foreach(j => g.checked(j, accept))
        g.completed(pos, cost.round(k).toLong, kept + 1, kept)
        pos += kept
      pos += 1
      k
    }
    assert(widths.drop(2).count(_ >= 2) >= 6, clues(widths))
    assert(!g.probing)
  }

  test("a measured losing window backs off after evidence, a successful probe resumes on its next turn") {
    val cost = DenseDraftCost(_ => 100, 100, 3)
    val g = cost.gate(Some(1))
    for pos <- 1 to 8 do
      assert(!g.probing)
      g.completed(pos, 120, 1, 0)
    assert(g.probing)
    assertEquals(g.start(4, 11, true), 0)
    assertEquals(g.start(4, 12, true), 1)
    g.completed(12, 110, 1, 0)
    assertEquals(g.start(4, 19, true), 0)
    assertEquals(g.start(4, 20, true), 1)
    g.completed(20, 110, 2, 1)
    assert(!g.probing && g.start(4, 22, true) > 1)
  }

  test("a paused gate probes two guesses when one exceeds its remaining credit") {
    val gate = DenseDraftCost(n => if n == 2 then 900 else 100, 100, 1).gate(None)
    (1 to 8).foreach(pos => gate.completed(pos, 120, 1, 0))
    assert(gate.probing)
    assertEquals(gate.start(4, 11, true), 0)
    assertEquals(gate.start(4, 12, true), 2)
  }

  test("a changing or wholly rejecting request stays within its cumulative allowance even across probes") {
    val plain = 100e6
    val paired = plain + 2 * plain / 4096
    assert(DenseDraftCost.fitsQuiet(paired, plain, 4096))
    assert(!DenseDraftCost.fitsQuiet(1.01 * plain, plain, 4096))
    val cost = DenseDraftCost(n => paired + (n - 1) * 35e6, plain, 8e6)
    for text <- Seq("-" * 4096, "--" + "+" * 36 + "-" * 2000, ("----++++" * 512)) do
      val r = DenseDraftReplay.run(cost, text, catchup = 20)
      assert(r.rounds > 2)
      assert(r.nanos <= text.length * paired + DenseDraftGate.Allowance * plain, clues(r))
      assert(r.nanos <= (text.length + DenseDraftGate.Allowance + DenseDraftCost.QuietAllowance) * plain, clues(r))
    val g = cost.gate(None)
    g.completed(1, (30 * plain).toLong, 1, 0)
    (2 until 130).foreach(p => assertEquals(g.start(8, p, true), 0))
    assert(cost.gate(None).start(8, 1, true) > 0)
  }

  // Extracted by DenseDraftReplay.logs. Each column preserves its output position.
  // Round two exposes verdicts through the next pass start. Round three also
  // logs first guesses shadowed by an ordinary step. Gaps remain unobserved.
  private val llama2 = Vector(
    "-?+?++?+-+-+-+?--?????????????????????????????????????????????????????+-???????????????????????????",
    "-??????????????????????????????????????????????????????????????-???????????????????????????????????")
  private val qwen2 = Vector(
    "+++-++?-?+++-+-+++++++?+++-+-+++++++?+++-++-++--+++-+-++++-+-+++++++?+-++++--+--++--++--++--+-+++??",
    "+++-++?--????+-++++?++-+++-+-++++++++++++++-++--+++-+-++++-+-+++++++++-++++--+--++--++--+--+-??????")
  private val qwen3 = Vector(
    "+?+-+++?-+?+?+?+?+?+?+?+?+?+?+?+?+?+?+?+?+?-+?--+?+?+?+?+?-+?+?+?+?+?+?+?+?--+?-+?--+?--++--+-+?+??",
    "+?+-+++?-+?+?+-+?++?+?-+++?+--+?+++?+?+?++?-++--+?+?+?+?+?-+-+?+?+?+?+?++?+--+--+?--+?--++--+-+?+??")

  private def replay(traces: Seq[String], prompt: Int, ms: Map[Int, Double], plain: Double, step: Double) =
    val cost = DenseDraftReplay.prices(ms, plain, step)
    traces.zipWithIndex.map { (trace, i) =>
      assertEquals(trace.length, 99)
      val r = DenseDraftReplay.run(cost, trace, if i == 0 then prompt else 0, ms.keys.max - 1)
      assert(r.nanos <= r.tokens * cost.paired + DenseDraftGate.Allowance * cost.plain(cost.paired), clues(r))
      r
    }

  test("replay both recorded round-two requests and the A4000 round-three verdicts at measured pass costs") {
    val llama = replay(llama2, 20, Map(1 -> 497.515, 2 -> 1065.215, 3 -> 1192.785, 4 -> 1363.5,
      5 -> 1569.62, 30 -> 1987.51, 31 -> 1922.1, 32 -> 1896.2), 458.15, 2.43)
    val q2 = replay(qwen2, 19, Map(1 -> 341.375, 2 -> 842.075, 3 -> 1263.005, 4 -> 964.355, 5 -> 1270.175,
      7 -> 684.89, 8 -> 684.63, 13 -> 856.41, 15 -> 748.13, 32 -> 792.49), 283.685, 8.22)
    val q3 = replay(qwen3, 19, Map(1 -> 261.37, 2 -> 425.35), 205.19, 13.85)
    val results = llama ++ q2 ++ q3
    results.lazyZip(Seq(1.923, 1.949, 3.963, 2.898, 3.844, 3.786)).foreach((r, rate) => assertEqualsDouble(r.rate, rate, 0.001))
  }

  test("round-four loaded product curves reprice the judged positions and the 4090 round-three pass counts") {
    val qwenRates = Seq(34.955, 18.655, 13.309, 10.387, 9.661, 7.298, 5.820, 5.884)
    val qwen = qwenRates.zipWithIndex.map((rate, i) => i + 1 -> (215.7 + 5726.0 * 13 / 19 * (1 / rate - 1 / qwenRates.head))).toMap
    val a4000 = replay(qwen3, 19, qwen, 215.7, 30.4)
    def curve(one: Double, bytes: Double, first: Double, eight: Double) =
      (1 to 8).map(n => n -> (one + bytes * (1 / eight - 1 / first) * (n - 1) / 7)).toMap
    val prepared = curve(430.0, 19501, 51.2, 15.1)
    val mapped = curve(419.7, 19501.0 * 33 / 38, 50.3, 7.7)
    val sparse = replay(llama2, 20, prepared, 430.0, 29.91)
    (a4000 ++ sparse).lazyZip(Seq(4.497, 4.639, 2.282, 2.238)).foreach((r, rate) => assertEqualsDouble(r.rate, rate, 0.001))
    // The 4090 timed run reports two prompt passes, 106 decode passes,
    // 193 proposals and 198 delivered tokens. Counts retain widths but lose order.
    val counts = Seq(70, 2, 14, 2, 14, 3, 1)
    for (ms, step, slower, faster) <- Seq((prepared, 29.91, 2.924, 2.998), (mapped, 30.64, 2.409, 2.461)) do
      val work = counts.zipWithIndex.map((count, i) => count * ms(i + 1)).sum + 193 * step
      assertEqualsDouble(198000 / work, faster, 0.001)
      assertEqualsDouble(198000 / (work + (20 + 36) * step), slower, 0.001)
  }

  test("two round-four misses leave room for sustained round-one agreement") {
    // Round one kept totals only. Put two misses first as a stress case, then
    // supply its recorded numbers of matches and remaining misses in both orders.
    val ms = Map(1 -> 430.0, 8 -> 1340.58)
    for (matches, made) <- Seq(57 -> 60, 60 -> 74, 42 -> 47); rest = "-" * (made - matches - 2) do
      for trace <- Seq("--" + "+" * matches + rest, "--" + rest + "+" * matches) do
        val r = DenseDraftReplay.run(DenseDraftReplay.prices(ms, 430, 29.91), trace, limit = 7)
        assert(r.kept > 0 && r.rounds > 2, clues(r))
        assert(r.nanos <= (trace.length + DenseDraftGate.Allowance) * 430e6)
  }
