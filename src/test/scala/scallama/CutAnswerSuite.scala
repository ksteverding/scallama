package scallama

/** What the command line says when an answer did not end where the model would have ended it. */
class CutAnswerSuite extends munit.FunSuite:
  test("an answer the model ended needs no word"):
    assertEquals(Messages.cut(FinishReason.Stop, 100, 50, 4096, 40960), None)

  test("the two limits are told apart, each with what lifts it"):
    assertEquals(Messages.cut(FinishReason.Length, 100, 150, 4096, 40960), Some("The answer was cut by --max-tokens 100: raise it, or leave it out, for a longer answer."))
    assertEquals(
      Messages.cut(FinishReason.Context, Int.MaxValue, 1024, 1024, 40960),
      Some("The answer was cut because the context of 1024 positions is full: start with a larger one for a longer answer (for example --context 2048)."),
    )

  test("a larger context is named only where the model takes one, and no larger than it takes"):
    assert(Messages.cut(FinishReason.Context, 100, 4096, 4096, 6000).get.endsWith("(for example --context 6000)."))
    assertEquals(
      Messages.cut(FinishReason.Context, 100, 2048, 2048, 2048),
      Some("The answer was cut because the context of 2048 positions is full: that is the most this model takes, so a longer answer needs a shorter prompt."),
    )

  test("a conversation that is full says so, and that /clear begins a new one"):
    assertEquals(
      Messages.conversationFull(1024, 1024, 40960),
      "The conversation has filled the context of 1024 positions: this answer was cut, and no further message can be taken until /clear begins a new conversation. " +
        "A longer one needs a new start with a larger context (for example --context 2048).",
    )
    assert(Messages.conversationFull(2048, 2048, 2048).endsWith("until /clear begins a new conversation (2048 positions are the most this model takes)."))

  test("a memory cutoff names the available memory for both an answer and a conversation"):
    val cutoff = "the available memory cannot hold more positions (context limit 131072)."
    assertEquals(Messages.cut(FinishReason.Context, Int.MaxValue, 30000, 131072, 131072), Some(s"The answer was cut after 30000 positions: $cutoff"))
    assertEquals(
      Messages.conversationFull(30000, 131072, 131072),
      s"The conversation can go no further, after 30000 positions: this answer was cut, and no further message can be taken until /clear begins a new conversation. ${cutoff.capitalize}",
    )

  test("an answer has no limit unless one is given, and what ended it is said behind it"):
    assertEquals(Main.answerLimit(Args.parse(Nil)), Int.MaxValue)
    assertEquals(Main.answerLimit(Args.parse(List("--max-tokens", "7"))), 7)
    val full = CompletionResult("", FinishReason.Context, 1000, 0, 24, 1, 1)
    assertEquals(Messages.ended(full, Int.MaxValue, 1024, 2048), Messages.cut(FinishReason.Context, Int.MaxValue, 1024, 1024, 2048).toSeq)
    assertEquals(Messages.ended(full.copy(finish = FinishReason.Stop), 7, 1024, 2048), Nil)

  test("both cuts are `length` to an HTTP client"):
    assertEquals(FinishReason.values.toSeq.map(_.tag), Seq("stop", "length", "length"))
