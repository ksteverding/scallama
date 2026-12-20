package scallama

class PromptLookupSuite extends munit.FunSuite:
  /** An index over `seed`, caught up with `written` as the engine would: the whole text once. */
  private def index(seed: Seq[Int], written: Seq[Int] = Seq.empty): PromptLookup.Index =
    val made = PromptLookup.Index(seed.toArray)
    made.add(written)
    made

  test("the longest n-gram that occurred before wins, with backoff to the shorter ones") {
    // The end `2, 3, 4` occurred after `1`: the three-gram drafts the whole repeated
    // suffix, not what followed the single `4`.
    val made = index(Seq(1, 2, 3, 4), Seq(2, 3, 4))
    assertEquals(made.draft(8).map(_.toSeq), Some(Seq(2, 3, 4)))
  }

  test("backoff reaches a single token where no longer end has occurred before") {
    // `S = [9, 9, 4, 5, 4]`: the last `4` has occurred, the end `5, 4` has not, so the
    // one-gram drafts what followed the earlier `4`, reaching behind into written text.
    val made = index(Seq(9, 9, 4, 5), Seq(4))
    assertEquals(made.draft(8).map(_.toSeq), Some(Seq(5, 4)))
  }

  test("the most recent earlier occurrence wins") {
    // `5, 6` occurs twice; the later one is followed by `7, 8`, the earlier by `6, 0`.
    val made = index(Seq(5, 6, 0, 0, 5, 6), Seq(7, 8, 5, 6))
    assertEquals(made.draft(2).map(_.toSeq), Some(Seq(7, 8)))
  }

  test("a draft is never longer than what the pass has room to check") {
    // The end `3, 4` occurred after `1, 2`; four tokens of what followed it are still
    // behind the end, of which the pass has room for at most two here.
    val made = index(Seq(1, 2, 3, 4, 5, 6, 7), Seq(3, 4))
    assertEquals(made.draft(1).map(_.toSeq), Some(Seq(5)))
    assertEquals(made.draft(3).map(_.toSeq), Some(Seq(5, 6, 7)))
    assertEquals(made.draft(8).map(_.toSeq), Some(Seq(5, 6, 7, 3, 4)))
  }

  test("nothing is drafted where no end has occurred before") {
    val made = index(Seq(7, 7, 7), Seq(9))
    assertEquals(made.draft(8), None)
  }

  test("the suffix itself is not an occurrence: the match must end before it") {
    // One `9` alone drafts nothing; once another is written, the second has occurred before
    // and drafts what followed the first — the `9` itself, for text that repeats.
    val made = PromptLookup.Index(Array(9))
    assertEquals(made.draft(8), None)
    made.add(Seq(9))
    assertEquals(made.draft(8).map(_.toSeq), Some(Seq(9)))
  }

  test("the index grows with what the request writes, and finds what it has not yet") {
    // Nothing in the prompt `1, 2, 3, 4` has occurred before; writing `1, 2` again makes
    // the second a match whose draft is the prompt's own continuation.
    val made = PromptLookup.Index(Array(1, 2, 3, 4))
    assertEquals(made.draft(8), None)
    made.add(Seq(1, 2))
    assertEquals(made.draft(8).map(_.toSeq), Some(Seq(3, 4, 1, 2)))
  }

  test("the whole text is searched, prompt and written together") {
    // The written part repeats the prompt's beginning; the draft comes from there.
    val made = index(Seq(1, 2, 3, 4), Seq(1, 2))
    assertEquals(made.draft(2).map(_.toSeq), Some(Seq(3, 4)))
  }
