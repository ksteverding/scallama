package scallama.tokenizer

import templates.Qwen3Coder

class XmlToolHistorySuite extends munit.FunSuite:
  private val templates = Seq("Granite" -> ChatTemplate.Granite4, "Coder publisher" -> Qwen3Coder(""),
    "Coder GGUF" -> Qwen3Coder("macro render_item_list("))
  private val tool = ujson.read("""{"name":"echo","parameters":{"type":"object","properties":{
    "arr":{"type":"array"},"obj":{"type":"object"},"raw":{"type":"string"},"n":{"type":"integer"}}}}""")

  private def replay(template: ChatTemplate, args: ujson.Value): String =
    val messages = Seq(Message(Role.User, "Echo"), Message(Role.Assistant, "", Seq(ToolCall("echo", args))), Message(Role.Tool, "OK"))
    val prompt = template.render(messages, false, Seq(tool))
    val from = prompt.lastIndexOf("<tool_call>\n<function=echo>")
    assert(from >= 0)
    val end = prompt.indexOf("</tool_call>", from)
    assert(end >= 0)
    prompt.substring(from, end + "</tool_call>".length)

  private def read(template: ChatTemplate, chunks: Seq[String]): ujson.Value =
    val reader = ResponseReader(template, false, Seq(tool)).automatic
    val events = chunks.flatMap(reader.feed) ++ reader.finish()
    assertEquals(events.collect { case ResponseEvent.CallStart(name) => name }, Seq("echo"))
    assertEquals(events.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true))
    HistoryJson(events.collect { case ResponseEvent.Arguments(s) => s }.mkString)

  test("Granite's tool catalog escapes a function field name as JSON") {
    val fn = ujson.Obj("name" -> "echo", "a\"b\\c" -> ujson.Str("v"))
    val prompt = ChatTemplate.Granite4.render(Seq(Message(Role.User, "Hi")), thinking = false, Seq(fn))
    assert(prompt.contains("\"a\\\"b\\\\c\": \"v\""), prompt)
  }

  test("XML history protects parameter terminators in collection keys and values and preserves source integers") {
    val large = "9007199254740993"
    val huge = "-" + "9" * 350
    val args = HistoryJson(s"""{"arr":[{"</parameter>":["before</parameter>after", $large]}],
      "obj":{"k</parameter>":$huge,"plain":"<ok></parameterX>"},"n":$large,"raw":"<ok></parameterX>"}""")
    for (name, template) <- templates do
      val wire = replay(template, args)
      assertEquals("</parameter>".r.findAllIn(wire).size, 4, name)
      assert(wire.contains("<ok></parameterX>"), name)
      for chunks <- Seq(Seq(wire), wire.map(_.toString)) do
        val parsed = read(template, chunks)
        assertEquals(parsed("arr")(0)("</parameter>")(0).str, "before</parameter>after", name)
        assertEquals(PyJson.scalar(parsed("arr")(0)("</parameter>")(1)), large, name)
        assertEquals(PyJson.scalar(parsed("obj")("k</parameter>")), huge, name)
        assertEquals(PyJson.scalar(parsed("n")), large, name)
        assertEquals(parsed("obj")("plain").str, "<ok></parameterX>", name)
        assertEquals(parsed("raw").str, "<ok></parameterX>", name)
  }

  test("XML history preserves terminal CR and existing LF and CRLF in raw strings across chunk boundaries") {
    for (name, template) <- templates; value <- Seq("\r", "line\r", "\r\ntext\r\r", "line\n", "line\r\n", "") do
      val wire = replay(template, ujson.Obj("raw" -> value))
      for i <- 0 to wire.length do
        val parsed = read(template, Seq(wire.take(i), wire.drop(i)))
        assertEquals(parsed("raw").str, value, clues(name, i))
      val buffered = ResponseReader(template, false, Seq(tool))
      val calls = (buffered.feed(wire) ++ buffered.finish()).collect { case ResponseEvent.Calls(cs) => cs }.flatten
      assertEquals(calls.map(_.arguments("raw").str), Seq(value), name)
  }

  test("Granite 4 takes the white space off what it said before a call, in the steps before the last question") {
    val steps = Seq(Message(Role.User, "Look."), Message(Role.Assistant, " I look. ", Seq(ToolCall("clock", ujson.Obj()))), Message(Role.Tool, "12:30"),
      Message(Role.User, "And?"))
    val prompt = ChatTemplate.Granite4.render(steps, thinking = true)
    assert(prompt.contains("<|im_start|>assistant\n<think></think>I look.\n<tool_call>"), prompt)
  }

  test("G32-014 Granite 4 preserves prose ending in think> as an ordinary answer") {
    val answer = "The words are I think>"
    val turns = Seq(Message(Role.User, "Quote the words."), Message(Role.Assistant, answer))
    val prompt = ChatTemplate.Granite4.render(turns, thinking = true)
    assert(prompt.contains(s"<|im_start|>assistant\n<think></think>$answer<|im_end|>"), prompt)
  }
