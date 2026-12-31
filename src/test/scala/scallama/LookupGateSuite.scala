package scallama

import scala.collection.mutable

/** The lookup gate on its own: what the model kept of earlier bursts and what a wider
  * checking pass costs decide whether a request is drafted for, not a number from any
  * card. A request whose drafts are rejected stops proposing and probes again later; one
  * whose drafts are kept goes on; a cheaper pass lets lower acceptance draft.
  */
class LookupGateSuite extends munit.FunSuite:
  /** A gate that has heard `keptCount` of `drafted` tokens kept in each of `passes` bursts. */
  private def gate(drafted: Int, keptCount: Int, passes: Int): LookupGate =
    val made = LookupGate()
    (0 until passes).foreach(_ => made.note(drafted, keptCount))
    made

  test("a cold gate tries the cheapest width on the first pass, and the pass after a checked burst stays plain") {
    val made = LookupGate()
    val cost = (_: Int) => None
    // The first pass trials one row — a cold gate cannot judge, so it tries. No burst
    // was made, so nothing is checked; the next pass trials again.
    assertEquals(made.draftRows(8, 1, cost), Some(1))
    assertEquals(made.draftRows(8, 1, cost), Some(1))
    // One the text fills and a pass checks: the pass after it stays plain, so its
    // width is timed as well — the comparison the trials are for.
    made.note(1, 1)
    assertEquals(made.draftRows(8, 1, cost), None)
    made.note(1, 0)
    // The first place is kept at the prior rate now (one of two), worth no more than
    // a drafted token was before any was checked, so the trials wait for the probe.
    assert(made.draftRows(8, 1, cost).isEmpty)
  }

  test("perfect cold trials alternate with plain turns at one, two and eight lanes") {
    for lanes <- Seq(1, 2, 8) do
      val made = LookupGate()
      val cost = (_: Int) => None
      (0 until 5).foreach { _ =>
        assertEquals(made.draftRows(8, lanes, cost), Some(1))
        made.note(1, 1)
        assertEquals(made.draftRows(8, lanes, cost), None)
      }
  }

  test("a longer burst that beats plain decoding can still lose to a shorter one") {
    val made = gate(4, 4, 20)
    val cost = Map(1 -> 0.05, 2 -> 0.1, 3 -> 0.9)
    assert(made.expected(3) > cost(3))
    assertEquals(made.draftRows(8, 1, cost.get), Some(2))
  }

  test("a request whose drafts are mostly rejected stops proposing after a few passes") {
    // Nothing is kept of a burst: with the prior halved away at the first place, a few
    // passes leave acceptance far under the cost of even one extra row.
    val made = gate(3, 0, 5)
    val cost = (k: Int) => Some(0.5 * k)
    assertEquals(made.draftRows(8, 1, cost), None)
    assertEquals(made.draftRows(8, 1, cost), None)
  }

  test("a request that stopped drafting probes again every Probe passes, and keeps probing") {
    val made = gate(3, 0, 5)
    val cost = (k: Int) => Some(0.5 * k)
    val probes = mutable.ArrayBuffer.empty[Option[Int]]
    (0 until LookupGate.Probe * 2 + 3).foreach(_ => probes += made.draftRows(8, 1, cost))
    // No burst before the probe is due; from the `Probe`-th quiet pass on the probe comes
    // every pass, whatever the quiet count is — a probe the text does not fill waits no
    // longer than a probe a pass checked, for only a checked burst spends the quiet.
    assertEquals(probes.take(LookupGate.Probe - 1).toSeq, Seq.fill[Option[Int]](LookupGate.Probe - 1)(None))
    assert(probes.drop(LookupGate.Probe - 1).forall(_.contains(1)), "a probe came only every Probe-th pass")
  }

  test("probes that keep nothing come ever more rarely, until one keeps a token or another request begins") {
    val made = gate(3, 0, 5)
    val cost = (k: Int) => Some(0.5 * k)
    /** The passes up to the next probe, of which the model keeps `held` tokens. */
    def probe(held: Int): Int =
      val waited = Iterator.continually(made.draftRows(8, 1, cost)).indexWhere(_.isDefined) + 1
      made.note(1, held)
      waited
    assertEquals(Seq.fill(5)(probe(held = 0)), Seq(16, 32, 64, 128, 128))
    assertEquals(probe(held = 1), 128)
    assertEquals(Seq.fill(2)(probe(held = 0)), Seq(16, 32))
    made.begun()
    assertEquals(probe(held = 0), 16)
  }

  test("two requests whose probes fail in one pass wait as long for the next as after one that failed") {
    val made = gate(3, 0, 5)
    val cost = (k: Int) => Some(0.5 * k)
    (1 until LookupGate.Probe).foreach(_ => assertEquals(made.draftRows(8, 1, cost), None))
    assertEquals(Seq.fill(2)(made.draftRows(8, 1, cost)), Seq(Some(1), Some(1)))
    made.note(1, 0)
    made.note(1, 0)
    assertEquals(Iterator.continually(made.draftRows(8, 1, cost)).indexWhere(_.isDefined) + 1, 2 * LookupGate.Probe)
  }

  test("a probe that is kept reopens the gate") {
    val made = gate(3, 0, 5)
    val cost = (k: Int) => Some(0.5 * k)
    // The quiet passes bring a probe — from the `Probe`-th quiet pass on one comes
    // every pass — and the answer has turned to quoting, so every probe is kept
    // whole. A probe the pass checked resets the quiet count, so the next waits for
    // it to build again; what reopens the gate is the first place rising with each
    // kept probe, until one row pays and drafting no longer waits for a probe.
    (0 until LookupGate.Probe - 1).foreach(pass => assertEquals(made.draftRows(8, 1, cost), None, s"a probe came before its time on pass $pass"))
    (0 until 5).foreach { probe =>
      assert(made.draftRows(8, 1, cost).isDefined, s"no probe came before probe $probe")
      made.note(1, 1)
      // The probe that pays comes without waiting once enough are kept.
      if probe < 4 then (0 until LookupGate.Probe - 1).foreach(quiet => assertEquals(made.draftRows(8, 1, cost), None, s"a probe came before its time after probe $probe"))
    }
    assert(made.draftRows(8, 1, cost).isDefined, "a kept probe did not reopen the gate")
  }

  test("the cost decides: a cheaper pass lets lower acceptance draft") {
    // A burst of three of which the model keeps one, in each of many passes.
    val made = gate(3, 1, 30)
    // A pass twice as dear as a plain step per extra row never pays on this acceptance;
    // one far cheaper does.
    val dear    = (k: Int) => Some(1.0 * k)
    val cheaper = (k: Int) => Some(0.02 * k)
    assertEquals(made.draftRows(8, 1, dear), None, "a dear pass was drafted for on thin acceptance")
    assert(made.draftRows(8, 1, cheaper).isDefined, "a cheap pass was not drafted for")
  }

  test("a width never measured is tried one row beyond the widest that pays, never leapt past") {
    val made = gate(2, 2, 20)
    // Only the first three widths have been timed; the third pays best.
    val timed = mutable.Map(1 -> 0.4, 2 -> 0.6, 3 -> 0.5)
    val cost = (k: Int) => timed.get(k)
    assertEquals(made.draftRows(8, 1, cost), Some(4))
  }

  test("a longer burst that lost while its passes were slow is tried again, and taken once they are not") {
    // Every token is kept. A pass with four of them was timed while experts were missing from the card.
    val made = gate(3, 3, 60)
    val timings = mutable.Map.from((0 to 3).map(k => k -> DraftLength.Timing(9, 100 + 20.0 * k)) :+ (4 -> DraftLength.Timing(2, 300)))
    val chosen = (1L to 5L * LookupGate.Refresh).map { pass =>
      val k = made.draftRows(4, 1, k => timings(k).measured.map(_ / 100 - 1)).get
      made.note(k, k)
      timings(k) = timings(k).observe(100 + 20 * k, now = pass)
      k
    }
    assertEquals(chosen.take(LookupGate.Refresh).toSeq, Seq.fill(LookupGate.Refresh - 1)(3) :+ 4)
    assertEquals(chosen.takeRight(LookupGate.Refresh).distinct.toSeq, Seq(4))
  }

  test("the price of a burst is the whole pass it widens, not one request's share of it") {
    // A pass four requests wide whose bursts make it a fifth slower: the four rows cost
    // 0.8 of its tokens, not 0.2, so a burst whose model keeps less than that of four
    // tokens does not pay however many requests share the pass.
    val made = gate(3, 1, 30)
    // A pass four requests wide whose bursts add three tenths of a plain step a row:
    // one row costs it 1.2 of its tokens, not 0.3, and this request's bursts keep
    // about one token, so none pays however many requests share the pass.
    val cost = (k: Int) => Some(0.3 * k)
    assertEquals(made.draftRows(8, tokens = 4, cost), None, "a quarter of a pass's price was read as one request's share")
    assert(made.draftRows(8, tokens = 1, cost).isDefined, "the same burst was not drafted for a single request")
  }

  test("a narrow width that lost by less than its neighbour may pay at the next width") {
    // Only one row has been measured, at a cost more than a kept token of the bursts
    // here (their first place is kept half the time) but less than the two their kept
    // runs reach — the next width is tried, for its cost cannot be below the one measured.
    val made = LookupGate()
    (0 until 20).foreach(pass => made.note(2, if pass % 2 == 0 then 2 else 0))
    val cost = (k: Int) => if k == 1 then Some(0.6) else None
    assertEquals(made.draftRows(8, 1, cost), Some(2))
  }

  test("a next width that cannot pay is not tried") {
    // The same history, against a cost even two kept tokens do not cover.
    val made = LookupGate()
    (0 until 20).foreach(pass => made.note(2, if pass % 2 == 0 then 2 else 0))
    val cost = (k: Int) => if k == 1 then Some(1.2) else None
    assertEquals(made.draftRows(8, 1, cost), None)
  }

  test("a burst stopped at its first rejection does not record rejections behind it") {
    val made = LookupGate()
    // Twenty bursts of four of which only the first token was kept: the pass read and
    // rejected the second, and the two places behind it were never reached. Their prior
    // of one kept of two stands, instead of twenty rejections no pass saw.
    (0 until 20).foreach(_ => made.note(4, 1))
    val reach2 = made.expected(2) - made.expected(1)
    val reach3 = made.expected(3) - made.expected(2)
    val reach4 = made.expected(4) - made.expected(3)
    assertEqualsDouble(reach3, reach2 / 2, 1e-12)
    assertEqualsDouble(reach4, reach3 / 2, 1e-12)
  }

  test("an empty burst is not held against the request") {
    val made = LookupGate()
    val cost = (k: Int) => Some(0.05 * k)
    // A burst allowed but never made (the text did not repeat): the gate hears nothing,
    // and its next decision is the same as before.
    val first = made.draftRows(4, 1, cost)
    made.note(0, 0)
    assertEquals(made.draftRows(4, 1, cost), first)
  }

  test("a burst a pass never checked leaves the probe due") {
    val made = LookupGate()
    val timed = mutable.Map(1 -> 0.4)
    val cost = (k: Int) => timed.get(k)
    // The gate offers a burst right away — one row is measured to pay — and the text
    // does not repeat: no pass checks one, so the quiet passes keep counting and the
    // probe stays due. That the gate drafted is said before the note below, so what the
    // note reopens is a request the gate had in fact drafted for.
    assert(made.draftRows(8, 1, cost).isDefined, "the gate offered no burst for a width that pays")
    made.note(1, 1) // an answer that starts repeating, checked at the first place.
    // The first width is measured now; one kept token in two pays 0.4, so the gate
    // drafts again without waiting a probe.
    assert(made.draftRows(8, 1, cost).isDefined, "the gate waited a probe for a width that pays")
  }

  test("a request that keeps under 30 % of its drafted tokens only probes, whatever the pass times say") {
    val free = (_: Int) => Some(0.0)
    // Prose kept about one token of seven: after enough evidence, bursts wait for the probe.
    val little = gate(drafted = 7, keptCount = 1, passes = 4)
    assert(little.keepsLittle)
    assert((1 until LookupGate.Probe).forall(_ => little.draftRows(8, 1, free).isEmpty))
    assertEquals(little.draftRows(8, 1, free), Some(1))
    // Edits kept two of five and go on drafting at a free pass.
    val kept = gate(drafted = 5, keptCount = 2, passes = 4)
    assert(!kept.keepsLittle)
    assert(kept.draftRows(8, 1, free).nonEmpty)
    // Too few drafted tokens are no evidence yet.
    assert(!gate(drafted = 1, keptCount = 0, passes = 3).keepsLittle)
  }
