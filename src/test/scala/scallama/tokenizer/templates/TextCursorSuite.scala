package scallama.tokenizer.templates

import scallama.tokenizer.ToolCall

class TextCursorSuite extends munit.FunSuite:
  private def word(from: TextCursor) = from.past("<").flatMap(_.upTo(">"))

  test("items are read until the end fits, with white space before each") {
    val read = TextCursor(" <a>\n<b> . rest").repeated(_.past("."))(word)
    assertEquals(read.map((words, rest) => (words, rest.text.substring(rest.at))), Some((Vector("a", "b"), " rest")))
    assertEquals(TextCursor("  ").repeated(_.end)(word).map((words, _) => words), Some(Vector.empty))
  }

  test("a text that breaks off or holds something else gives nothing") {
    for text <- Seq("<a> b", "<a", "<a><b") do assertEquals(TextCursor(text).repeated(_.end)(word), None, text)
  }

  test("a Muse Glimmer call that breaks off gives no call, also not those before it") {
    val call = "<atem:invoke name=\"f\"><atem:parameter name=\"a\">5</atem:parameter></atem:invoke>"
    def parse(text: String) = MuseGlimmerTools.parse(text, Nil)
    val whole = s"<atem:function_calls>\n$call $call</atem:function_calls>"
    assertEquals(parse(whole), Seq.fill(2)(ToolCall("f", ujson.Obj("a" -> 5))))
    for cut <- 1 until whole.length do assertEquals(parse(whole.take(cut)), Nil, whole.take(cut))
  }
