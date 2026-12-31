package scallama.tokenizer

import java.util.regex.Pattern
import scallama.FinishReason
import templates.Inkling2

/** What the reader makes of a response of Inkling 2 as the model samples it: messages of
  * reasoning, of an answer and of calls, whose frames are tokens.
  */
class Inkling2StreamSuite extends munit.FunSuite:
  import Inkling2.{EndMessage, EndTurn, InvokeJson, InvokeText, Model, Text, Thinking}
  private val template = Inkling2()
  private val tool = ujson.read("""{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}""")
  private val other = ujson.read("""{"type":"function","function":{"name":"other","parameters":{"type":"object","properties":{"flag":{"type":"boolean"}}}}}""")
  private val tools = Seq(tool, other)
  private val ids = Inkling2.frameTokens.zipWithIndex.map((tag, i) => tag -> (i + 1)).toMap
  private val controls = ids.map(_.swap)
  private val marker = Inkling2.frameTokens.map(Pattern.quote).mkString("|").r

  /** `text` as sampled: every mark of the format in it is a token, but one that begins at `skipAt`. */
  private def sampled(text: String, skipAt: Int = -1): SampledText =
    SampledText(text, marker.findAllMatchIn(text).filter(_.start != skipAt).map(m => SpecialToken(ids(m.matched), m.start, m.end)).toVector)

  private def feed(reader: ResponseReader, input: SampledText, width: Int): Seq[ResponseEvent] =
    (0 until input.text.length by width).flatMap(at => reader.feed(input.slice(at, (at + width).min(input.text.length))))

  private def read(wire: SampledText, width: Int = 4, offered: Seq[ujson.Value] = tools): Seq[ResponseEvent] =
    val reader = ResponseReader(template, thinking = true, offered, controls = controls)
    feed(reader, wire, width) ++ reader.finish()

  private def reasoning(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.Reasoning(text) => text }.mkString
  private def answer(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.Content(text) => text }.mkString
  private def calls(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.Calls(found) => found }.flatten
  private val weather = s"""${Model}get_weather$InvokeJson{"name":"get_weather","args":{"city":"Paris","days":3}}$EndMessage"""

  test("messages of reasoning and of an answer are read at every chunk width") {
    val wire = s"$Model${Thinking}think$EndMessage$Model${Text}answer$EndMessage$EndTurn"
    for width <- Seq(1, 2, 3, 5, 1000) do
      val pieces = read(sampled(wire), width)
      assertEquals((reasoning(pieces), answer(pieces), calls(pieces)), ("think", "answer", Nil), clues(width))
  }

  test("a call is read with its arguments, and several calls are several messages") {
    val second = s"""${Model}other$InvokeJson{"name":"other","args":{"flag":true}}$EndMessage$EndTurn"""
    for width <- Seq(1, 3, 17, 1000) do
      val pieces = read(sampled(s"$Model${Thinking}two calls$EndMessage$weather$second"), width)
      assertEquals(calls(pieces), Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 3)), ToolCall("other", ujson.Obj("flag" -> true))), clues(width))
      assertEquals((reasoning(pieces), answer(pieces)), ("two calls", ""))
  }

  test("a call stands under its message's name where it names none, has no arguments where it gives none, and is no call without an object of them") {
    def one(body: String) = read(sampled(s"${Model}other$InvokeJson$body$EndMessage$EndTurn"))
    assertEquals(calls(one("""{"args":{"flag":false}}""")), Seq(ToolCall("other", ujson.Obj("flag" -> false))))
    assertEquals(calls(one("""{"name":"other"}""")), Seq(ToolCall("other", ujson.Obj())))
    // What is not in the format the client sees as it was written.
    for body <- Seq("""{"name":"other","args":[1]}""", """{"name":"other","args":{"flag":""", "flag is true") do
      assertEquals(one(body), Seq(ResponseEvent.CallStart("other"), ResponseEvent.Arguments(body), ResponseEvent.CallEnd(false)), clues(body))
    assertEquals(read(sampled(s"${Model}other${InvokeText}flag is true$EndMessage$EndTurn")), Seq(ResponseEvent.CallStart("other"), ResponseEvent.Arguments("flag is true"), ResponseEvent.CallEnd(false)))
  }

  test("the token that ended the turn completes a call that reads, and a call that was cut off is none") {
    val body = weather.stripSuffix(EndMessage)
    def ended(reason: FinishReason, by: Option[Int]) =
      val reader = ResponseReader(template, thinking = true, tools, controls = controls)
      feed(reader, sampled(body), 5) ++ reader.finish(reason, by)
    assertEquals(calls(ended(FinishReason.Stop, Some(ids(EndTurn)))), Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris", "days" -> 3))))
    assertEquals(ended(FinishReason.Length, None), Seq(ResponseEvent.CallEnd(false)))
  }

  test("a mark that is spelled as ordinary text stays text of its message") {
    val wire = s"$Model${Text}literal $EndMessage stays$EndMessage$EndTurn"
    val pieces = read(sampled(wire, skipAt = wire.indexOf(EndMessage)))
    assertEquals((answer(pieces), reasoning(pieces)), (s"literal $EndMessage stays", ""))
  }

  test("an answer without its header keeps its blanks at every chunk width, and no mark in a wrong place reaches the client") {
    for width <- Seq(1, 2, 1000) do
      def one(wire: String) = { val pieces = read(sampled(wire), width); (reasoning(pieces), answer(pieces)) }
      assertEquals(one(s"December 26 \n\n is a day$EndMessage$EndTurn"), ("", "December 26 \n\n is a day"), clues(width))
      assertEquals(one(s"    print(1)$EndMessage$EndTurn"), ("", "    print(1)"), clues(width))
      assertEquals(one(s" \n${Thinking}Hm.$EndMessage \n${Text}Yes.$EndMessage \n$EndTurn"), ("Hm.", "Yes."), clues(width))
      assertEquals(one(s"${Thinking}Hm.$EndMessage${Text}Yes.$EndMessage$EndTurn"), ("Hm.", "Yes."), clues(width))
      assertEquals(one(s"$Model${Thinking}Hm.$Model${Text}Ye${Text}s.$EndMessage$EndTurn"), ("Hm.", "Yes."), clues(width))
  }

  test("without tools a call is nothing, the reader of one call ends with it, and nothing is read behind the turn's end") {
    val alone = read(sampled(s"$weather$Model${Text}done$EndMessage$EndTurn"), offered = Nil)
    assertEquals(alone.filter { case ResponseEvent.Content(_) => false; case _ => true }, Nil)
    assertEquals(answer(alone), "done")
    val single = ResponseReader(template, thinking = true, tools, controls = controls).single
    val pieces = feed(single, sampled(s"$weather$Model${Text}more$EndMessage$EndTurn"), 7) ++ single.finish()
    assertEquals((calls(pieces).map(_.name), answer(pieces)), (Seq("get_weather"), ""))
    assertEquals(answer(read(sampled(s"$Model${Text}one$EndMessage$EndTurn$Model${Text}two$EndMessage"))), "one")
  }

  test("a forced opening leaves the rest of the message to read: a call's arguments, or an answer that is JSON") {
    val opening = sampled(template.frameOpening + template.toolSyntax.fold("")(_.opening(Some("get_weather"), tools)))
    val forced = ResponseReader(template, thinking = false, tools, opening, controls = controls)
    val pieces = feed(forced, sampled(s"""{"city":"Paris"}}$EndMessage$EndTurn"""), 3) ++ forced.finish()
    assertEquals(calls(pieces), Seq(ToolCall("get_weather", ujson.Obj("city" -> "Paris"))))
    val json = ResponseReader(template, thinking = false, Nil, sampled(template.jsonOpening.text), controls = controls)
    assertEquals(answer(feed(json, sampled(s"""{"a":1}$EndMessage$EndTurn"""), 2) ++ json.finish()), """{"a":1}""")
  }
