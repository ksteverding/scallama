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
    assertEquals(made.draft(8).map(_.tokens.toSeq), Some(Seq(2, 3, 4)))
  }

  test("backoff reaches a single token where no longer end has occurred before") {
    // `S = [9, 9, 4, 5, 4]`: the last `4` has occurred, the end `5, 4` has not, so the
    // one-gram drafts what followed the earlier `4`, reaching behind into written text.
    val made = index(Seq(9, 9, 4, 5), Seq(4))
    assertEquals(made.draft(8).map(_.tokens.toSeq), Some(Seq(5, 4)))
  }

  test("the most recent earlier occurrence wins") {
    // `5, 6` occurs twice; the later one is followed by `7, 8`, the earlier by `6, 0`.
    val made = index(Seq(5, 6, 0, 0, 5, 6), Seq(7, 8, 5, 6))
    assertEquals(made.draft(2).map(_.tokens.toSeq), Some(Seq(7, 8)))
  }

  test("the place with the most in common with the end wins over a later one") {
    // `3, 4, 5, 6` occurs twice. The later place follows `8`, the earlier one `1, 2` as the end does.
    val made = index(Seq(1, 2, 3, 4, 5, 6, 90, 8, 3, 4, 5, 6, 91), Seq(1, 2, 3, 4, 5, 6))
    assertEquals(made.draft(1).map(_.tokens.toSeq), Some(Seq(90)))
    // Eight places are looked at: behind so many later ones the first is not found again.
    val far = index(Seq(1, 2, 3, 4, 5, 6, 90) ++ (0 until 8).flatMap(i => Seq(8, 3, 4, 5, 6, 91 + i)), Seq(1, 2, 3, 4, 5, 6))
    assertEquals(far.draft(1).map(_.tokens.toSeq), Some(Seq(98)))
  }

  test("a proposal is trusted by how much its place has in common with the end, and less where other places went on differently") {
    def trust(common: Int, split: Boolean): Option[Int] =
      val repeated = 1 to common
      // Another place of the last token, or of the last four, that goes on with something else.
      val other = if split then Seq(70) ++ repeated.takeRight(4.min(common)) ++ Seq(71) else Seq.empty
      index(other ++ Seq(80) ++ repeated ++ Seq(81, 82), repeated).draft(1).map(_.trust)
    assertEquals(Seq(1, 2, 4, 5, 8, 9, 20).map(trust(_, split = false)), Seq(1, 2, 2, 3, 3, 3, 3).map(Some(_)))
    assertEquals(Seq(1, 2, 4, 5, 8, 9, 20).map(trust(_, split = true)), Seq(0, 0, 0, 1, 1, 3, 3).map(Some(_)))
  }

  test("a draft is never longer than what the pass has room to check") {
    // The end `3, 4` occurred after `1, 2`; four tokens of what followed it are still
    // behind the end, of which the pass has room for at most two here.
    val made = index(Seq(1, 2, 3, 4, 5, 6, 7), Seq(3, 4))
    assertEquals(made.draft(1).map(_.tokens.toSeq), Some(Seq(5)))
    assertEquals(made.draft(3).map(_.tokens.toSeq), Some(Seq(5, 6, 7)))
    assertEquals(made.draft(8).map(_.tokens.toSeq), Some(Seq(5, 6, 7, 3, 4)))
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
    assertEquals(made.draft(8).map(_.tokens.toSeq), Some(Seq(9)))
  }

  test("rows of an image are never proposed, and a draft ends before them") {
    val image = Seq(-1, -2, -3)
    // `1` stands before the image and behind it. The later place wins, and the earlier one ends where the image begins.
    assertEquals(index(Seq(1, 2, 3) ++ image ++ Seq(1, 5, 6), Seq(1)).draft(8).map(_.tokens.toSeq), Some(Seq(5, 6, 1)))
    assertEquals(index(Seq(1, 2, 3) ++ image ++ Seq(5, 6), Seq(1)).draft(8).map(_.tokens.toSeq), Some(Seq(2, 3)))
    // Behind the later `1` there is nothing but the image, so the earlier one is taken, or none.
    assertEquals(index(Seq(1, 7, 1) ++ image ++ Seq(5), Seq(1)).draft(8).map(_.tokens.toSeq), Some(Seq(7, 1)))
    assertEquals(index(Seq(4, 1) ++ image ++ Seq(5), Seq(1)).draft(8), None)
  }

  test("the index grows with what the request writes, and finds what it has not yet") {
    // Nothing in the prompt `1, 2, 3, 4` has occurred before; writing `1, 2` again makes
    // the second a match whose draft is the prompt's own continuation.
    val made = PromptLookup.Index(Array(1, 2, 3, 4))
    assertEquals(made.draft(8), None)
    made.add(Seq(1, 2))
    assertEquals(made.draft(8).map(_.tokens.toSeq), Some(Seq(3, 4, 1, 2)))
  }

  test("an answer copies its text once enough tokens stand in the order of an earlier place") {
    val text  = (1 to 100).toArray
    val index = PromptLookup.Index(text)
    assert(!index.copies)
    index.add(200 +: (40 until 40 + PromptLookup.Copied - 1))
    assert(!index.copies)
    index.add(Seq(40 + PromptLookup.Copied - 1))
    assert(index.copies)
    index.add(Seq(200))
    assert(!index.copies)
  }

  test("the whole text is searched, prompt and written together") {
    // The written part repeats the prompt's beginning; the draft comes from there.
    val made = index(Seq(1, 2, 3, 4), Seq(1, 2))
    assertEquals(made.draft(2).map(_.tokens.toSeq), Some(Seq(3, 4)))
  }
