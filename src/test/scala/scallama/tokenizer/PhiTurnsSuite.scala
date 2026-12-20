package scallama.tokenizer

import scallama.tokenizer.ChatTemplate.Turns

/** Phi's three chat formats, as Microsoft's templates write them once its tokenizer has taken
  * the line breaks after the marks away again, and which file gets which.
  */
class PhiTurnsSuite extends munit.FunSuite:
  private val talk = Seq(Message(Role.System, "Be brief."), Message(Role.User, "Hi"), Message(Role.Assistant, "Hello"), Message(Role.User, "Bye"))
  private val marks = Set("<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>")
  // The templates of Phi 3 Mini, Phi 3 Medium and Phi 4 Mini, as their files hold them, in brief.
  private val mini     = "{% if message['role'] == 'system' %}{{'<|system|>\\n' + message['content'] + '<|end|>\\n'}}{% elif message['role'] == 'user' %}"
  private val medium   = "{% if (message['role'] == 'user') %}{{'<|user|>' + '\\n' + message['content'] + '<|end|>' + '\\n' + '<|assistant|>' + '\\n'}}{% elif (message['role'] == 'assistant') %}"
  private val fourMini = "{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"

  test("Phi 3 Mini and Phi 4 Mini write every message between its role's mark and the end mark") {
    for own <- Seq(Some(mini), Some(fourMini), None) do
      val format = ChatTemplate.select("phi3", marks, own).get
      assertEquals(format, Turns.Phi)
      assertEquals(format.render(talk, thinking = false), "<|system|>Be brief.<|end|><|user|>Hi<|end|><|assistant|>Hello<|end|><|user|>Bye<|end|><|assistant|>")
      assertEquals(format.render(talk.drop(1), thinking = false), "<|user|>Hi<|end|><|assistant|>Hello<|end|><|user|>Bye<|end|><|assistant|>")
  }

  test("Phi 3 Medium has no system turn: a system message opens the first user turn") {
    val format = ChatTemplate.select("phi3", marks, Some(medium)).get
    assertEquals(format, Turns.PhiMedium)
    assertEquals(format.render(talk, thinking = false), "<|user|>Be brief.\n\nHi<|end|><|assistant|>Hello<|end|><|user|>Bye<|end|><|assistant|>")
    assertEquals(format.render(talk.drop(1), thinking = false), Turns.Phi.render(talk.drop(1), thinking = false))
    // The answer is opened after every user message, also between two of them.
    assertEquals(format.render(Seq(Message(Role.User, "One"), Message(Role.User, "Two")), thinking = false), "<|user|>One<|end|><|assistant|><|user|>Two<|end|><|assistant|>")
  }

  test("empty system messages are skipped") {
    val format = Turns.PhiMedium
    val user = Message(Role.User, "Hi")
    assertEquals(format.render(Seq(Message(Role.System, ""), user), thinking = false), "<|user|>Hi<|end|><|assistant|>")
    assertEquals(format.render(Seq(Message(Role.System, "   "), user), thinking = false), "<|user|>Hi<|end|><|assistant|>")
    assertEquals(format.render(Seq(Message(Role.System, "")), thinking = false), "")
    assertEquals(format.render(Seq(Message(Role.User, "One"), Message(Role.System, ""), Message(Role.User, "Two")), thinking = false),
      "<|user|>One<|end|><|assistant|><|user|>Two<|end|><|assistant|>")
  }

  test("Phi 4 has ChatML's marks with a separator token and no line breaks") {
    val format = ChatTemplate.select("phi3", Set("<|im_start|>", "<|im_sep|>", "<|im_end|>"), None).get
    assertEquals(format, Turns.Phi4)
    assertEquals(
      format.render(talk, thinking = false),
      "<|im_start|>system<|im_sep|>Be brief.<|im_end|><|im_start|>user<|im_sep|>Hi<|im_end|><|im_start|>assistant<|im_sep|>Hello<|im_end|><|im_start|>user<|im_sep|>Bye<|im_end|><|im_start|>assistant<|im_sep|>",
    )
    // ChatML without the separator stays ChatML.
    assertEquals(ChatTemplate.select("phi3", Set("<|im_start|>", "<|im_end|>"), None).map(_.render(talk.take(2), thinking = false)), Some("<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"))
  }

  test("an answer ends at the end mark of its format") {
    assertEquals((Turns.Phi.stops, Turns.PhiMedium.stops, Turns.Phi4.stops), (Seq("<|end|>", "<|endoftext|>"), Seq("<|end|>", "<|endoftext|>"), Seq("<|im_end|>", "<|endoftext|>")))
  }
