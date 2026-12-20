package scallama.tokenizer

class GraniteChatSuite extends munit.FunSuite:
  private val start = "<|start_of_role|>"
  private val end = "<|end_of_role|>"
  private val stop = "<|end_of_text|>"
  private val marks = Set(start, end, stop)

  test("Granite 3 preserves spaces and separates the caller's text from role markers") {
    val format = ChatTemplate.select("granite", marks).get
    val content = s" $stop  "
    val turns = Seq(Message(Role.System, "Be brief."), Message(Role.User, "hi"),
      Message(Role.Assistant, "Hi!"), Message(Role.User, content))
    val parts = format.renderParts(turns, thinking = false)
    val expected = turns.map(m => s"$start${m.role.tag}$end${m.content}$stop\n").mkString + s"${start}assistant$end"
    assertEquals(parts.text, expected)
    assert(parts.parts.contains(PromptPart.Caller(content)))
    assertEquals(format.stops, Seq(stop))
    assertEquals(ChatTemplate.select("granite", marks - end), None)
    assertEquals(ChatTemplate.select("granite", marks - stop), None)
  }

  test("the default Granite 3 system message uses the date and spacing in the checkpoint") {
    val format = templates.Granite3Format(() => java.time.LocalDate.of(2026, 1, 2))
    val system = " Knowledge Cutoff Date: April 2024.\n Today's Date: January 02, 2026. You are Granite, developed by IBM. You are a helpful AI assistant."
    val expected = s"${start}system$end$system$stop\n${start}user${end}Hi$stop\n${start}assistant$end"
    assertEquals(format.render(Seq(Message(Role.User, "Hi")), thinking = false), expected)
  }
