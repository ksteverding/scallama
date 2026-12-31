package scallama.tokenizer

import java.util.regex.Pattern
import scallama.FinishReason
import templates.MuseGlimmer

class MuseGlimmerStreamSuite extends munit.FunSuite:
  private val template = MuseGlimmer.fromTemplate(None)
  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}""")
  private val other = ujson.read("""{"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{"flag":{"type":"boolean"}}}}}""")
  private val tools = Seq(tool, other)
  private val ids = MuseGlimmer.frameTokens.zipWithIndex.map((tag, i) => tag -> (i + 1)).toMap
  private val controls = ids.map(_.swap)
  private val marker = MuseGlimmer.frameTokens.map(Pattern.quote).mkString("|").r

  private def sampled(text: String): SampledText =
    SampledText(text, marker.findAllMatchIn(text).map(m => SpecialToken(ids(m.matched), m.start, m.end)).toVector)

  private def sampledExcept(text: String, skipAt: Int): SampledText =
    SampledText(text, marker.findAllMatchIn(text).filter(_.start != skipAt).map(m => SpecialToken(ids(m.matched), m.start, m.end)).toVector)

  private def feed(reader: ResponseReader, input: SampledText, width: Int): Seq[ResponseEvent] =
    (0 until input.text.length by width).flatMap(at => reader.feed(input.slice(at, (at + width).min(input.text.length))))

  test("reasoning and answer frames are read at every chunk width") {
    val wire = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>answer<|eot|>"
    for width <- Seq(1, 2, 3, 5, 1000) do
      val reader = ResponseReader(template, thinking = true, tools, controls = controls)
      val pieces = feed(reader, sampled(wire), width) ++ reader.finish()
      assertEquals(pieces.collect { case ResponseEvent.Reasoning(text) => text }.mkString, "think")
      assertEquals(pieces.collect { case ResponseEvent.Content(text) => text }.mkString, "answer")
      assertEquals(pieces.collect { case ResponseEvent.Commentary(text) => text }.mkString, "")
  }

  test("a tool call is read with typed arguments and several calls are several messages") {
    val first = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n" +
      "<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n" +
      "</atem:invoke>\n</atem:function_calls><|eom|>"
    val second = "<|start|>assistant to=other<|message|><atem:function_calls>\n<atem:invoke name=\"other\">\n" +
      "<atem:parameter name=\"flag\">true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
    for width <- Seq(1, 3, 17, 1000) do
      val reader = ResponseReader(template, thinking = true, tools, controls = controls)
      val pieces = feed(reader, sampled(first + second), width) ++ reader.finish()
      val calls = pieces.collect { case ResponseEvent.Calls(found) => found }.flatten
      assertEquals(calls, Seq(
        ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 3)),
        ToolCall("other", ujson.Obj("flag" -> true)),
      ))
  }

  test("a consumed eot stop completes a call and an unfinished call is marked invalid") {
    val body = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n" +
      "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    val reader = ResponseReader(template, thinking = true, tools, controls = controls)
    val pieces = feed(reader, sampled(body), 5) ++ reader.finish(FinishReason.Stop, Some(ids(MuseGlimmer.Eot)))
    assertEquals(pieces.collect { case ResponseEvent.Calls(found) => found }.flatten, Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris"))))
    val other = ResponseReader(template, thinking = true, tools, controls = controls)
    val ended = feed(other, sampled(body), 5) ++ other.finish(FinishReason.Stop, Some(ids.values.max + 1))
    assertEquals(ended.collect { case ResponseEvent.Calls(found) => found.size }, Seq(1), "ended by the vocabulary's own end token")
    val unfinished = ResponseReader(template, thinking = true, tools, controls = controls)
    assertEquals(feed(unfinished, sampled(body), 5) ++ unfinished.finish(FinishReason.Length), Seq(ResponseEvent.CallEnd(false)))
  }

  test("commentary is its own piece and a marker spelled as ordinary text stays content") {
    val wire = " to=commentary<|message|>working<|eom|><|start|>assistant to=user<|message|>literal <|eom|> stays<|eot|>"
    val inner = wire.indexOf("<|eom|>", wire.indexOf("literal"))
    val reader = ResponseReader(template, thinking = true, tools, controls = controls)
    val pieces = feed(reader, sampledExcept(wire, inner), 4) ++ reader.finish()
    assertEquals(pieces.collect { case ResponseEvent.Commentary(text) => text }.mkString, "working")
    assertEquals(pieces.collect { case ResponseEvent.Content(text) => text }.mkString, "literal <|eom|> stays")
  }

  test("a forced call opening leaves only the arguments to read") {
    val opening = template.toolSyntax.get.opening(Some("get_weather"), tools)
    val reader = ResponseReader(template, thinking = false, tools, sampled(opening), controls = controls)
    val rest = "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
    val pieces = feed(reader, sampled(rest), 3) ++ reader.finish()
    assertEquals(pieces.collect { case ResponseEvent.Calls(found) => found }.flatten, Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris"))))
  }

  test("the tools parser reads values by the offered schema and rejects malformed envelopes") {
    val text = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n" +
      "<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n" +
      "</atem:invoke>\n</atem:function_calls>"
    assertEquals(template.toolSyntax.get.parse(text, tools), Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 3))))
    assertEquals(template.toolSyntax.get.parse("<atem:function_calls>", tools), Nil)
    // A call of a function that was not offered is a call too; its values are read as JSON where they are.
    assertEquals(template.toolSyntax.get.parse(text, Seq(other)), Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 3))))
  }
