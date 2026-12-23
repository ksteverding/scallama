package scallama.cuda

/** The division of a layer's missing experts between the link and the processor. No card. */
class MissSharesSuite extends munit.FunSuite:
  // An upload of 160 µs, as measured with a PCIe 4 card.
  private def shares(start: Double, slot: Double) = MissShares(start * 1000, slot * 1000, 160 * 1000, 160 * 1000)

  test("both work at once, and end as close together as whole experts allow") {
    assertEquals(shares(start = 50, slot = 100).uploads(Seq(1, 1, 1, 1)), 2)
    assertEquals(shares(start = 100, slot = 300).uploads(Seq(1, 1, 1, 1)), 3)
    assertEquals(shares(start = 20, slot = 20).uploads(Seq.fill(8)(1)), 1)
    // An expert that several rows use costs the processor each of them and the link once.
    assertEquals(shares(start = 50, slot = 75).uploads(Seq(4, 1)), 1)
    assertEquals(shares(start = 50, slot = 75).uploads(Nil), 0)
  }

  test("experts that follow on each other come sooner than one at a time") {
    val lone = MissShares(50_000, 100_000, upload = 160_000, more = 160_000)
    val row  = MissShares(50_000, 100_000, upload = 160_000, more = 60_000)
    assertEquals((lone.uploads(Seq.fill(6)(1)), row.uploads(Seq.fill(6)(1))), (2, 4))
  }

  test("an upload is expected to take what the timed ones took, of one expert and of several") {
    val shares = MissShares.timed(50_000, 100_000, alone = 160_000, each = 60_000, several = 8)
    assertEquals((shares.onLink(1), shares.onLink(8)), (160_000.0, 480_000.0))
    // One expert that took longer than eight, by some disturbance: those after it add nothing, not less.
    assertEquals(MissShares.timed(50_000, 100_000, alone = 500_000, each = 60_000, several = 8).onLink(8), 500_000.0)
  }

  test("a single miss goes where it is served sooner, and to the card where that is the same") {
    assertEquals(shares(start = 50, slot = 75).uploads(Seq(1)), 0)
    assertEquals(shares(start = 100, slot = 75).uploads(Seq(1)), 1)
    assertEquals(shares(start = 80, slot = 80).uploads(Seq(1)), 1)
  }

  test("the division follows what the shares took, and one disturbed job does not turn it") {
    val slow = shares(start = 50, slot = 100)
    slow.processor.took(slow.onProcessor(4), nanos = 1_000_000_000L)
    assertEquals(slow.uploads(Seq(1, 1, 1, 1)), 2)
    (1 to 100).foreach(_ => slow.processor.took(slow.onProcessor(2), nanos = (4 * slow.onProcessor(2)).toLong))
    assertEquals(slow.uploads(Seq(1, 1, 1, 1)), 3)
    (1 to 200).foreach(_ => slow.processor.took(slow.onProcessor(2), nanos = slow.onProcessor(2).toLong))
    assertEquals(slow.uploads(Seq(1, 1, 1, 1)), 2)
  }
