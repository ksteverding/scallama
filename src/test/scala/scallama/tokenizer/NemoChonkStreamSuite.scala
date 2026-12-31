package scallama.tokenizer

import java.nio.charset.StandardCharsets.UTF_8
import scallama.Prompt

class NemoChonkStreamSuite extends munit.FunSuite:
  import NemoChonkPromptSuite.{encoder, tokenizer}
  import ResponseEvent.*
  import PromptText.{caller, template as sampled}

  private val template = ChatTemplate.select("nemochonk", tokenizer.specialToken(_).isDefined).get
  private val tools = Seq(ujson.Obj("name" -> "lookup"))
  private val args = """{"q":"🌦 } \"","a":["[THINK]","[TOOL_CALLS]"]}"""
  private val call = "[TOOL_CALLS]lookup[ARGS]" + args
  private val lookup = sampled("[TOOL_CALLS]lookup[ARGS]{}")
  private val valid = Seq(CallStart("lookup"), Arguments("{}"), CallEnd(true))
  private def production = encoder.reader(Prompt.Chat(Seq(Message(Role.User, "Hi")), tools = tools))

  // Only the grouping of adjacent text deltas can depend on the cut.
  private def combined(pieces: Seq[ResponseEvent]): Seq[ResponseEvent] =
    pieces.foldLeft(Vector.empty[ResponseEvent]) { (out, piece) =>
      (out.lastOption, piece) match
        case (Some(Content(a)), Content(b))     => out.init :+ Content(a + b)
        case (Some(Reasoning(a)), Reasoning(b)) => out.init :+ Reasoning(a + b)
        case (Some(Arguments(a)), Arguments(b)) => out.init :+ Arguments(a + b)
        case _ => out :+ piece
    }

  private def everySplit(wire: PromptText, fresh: => ResponseReader): Seq[ResponseEvent] =
    val input = SampledText.opening(wire, tokenizer)
    assertEquals(input.text, wire.text)
    val whole = fresh
    val result = combined(whole.feed(input) ++ whole.finish())
    for at <- 0 to input.text.length if at == input.text.length || !Character.isLowSurrogate(input.text(at)) do
      val reader = fresh
      val pieces = reader.feed(input.slice(0, at)) ++ reader.feed(input.slice(at, input.text.length)) ++ reader.finish()
      assertEquals(combined(pieces), result, clues(wire, at))
    result

  test("only a sampled opener starts a call, while thought and argument markers also work as text") {
    for ordinary <- Seq(false, true) do
      def mark(text: String) = if ordinary then caller(text) else sampled(text)
      val thought = mark("[THINK]") ++ lookup ++ mark("[/THINK]")
      val wire = caller(lookup.text) ++ thought ++ sampled("[TOOL_CALLS]") ++ mark("lookup[ARGS]{}")
      val expected = Seq(Content(lookup.text), Reasoning(lookup.text)) ++ valid
      assertEquals(everySplit(wire, production.automatic), expected, ordinary)
  }

  test("whole and streaming readers recover a sampled call at every split after a malformed call") {
    val header = "[TOOL_CALLS]lookup[ARGS]"
    val broken = Seq(
      sampled("[TOOL_CALLS][ARGS]{}") -> Seq(Content("[TOOL_CALLS][ARGS]{}"), CallEnd(false)),
      sampled("[TOOL_CALLS]bad") -> Seq(Content("[TOOL_CALLS]bad"), CallEnd(false)),
      sampled(header + "oops") -> Seq(CallStart("lookup"), Arguments("oops"), CallEnd(false)),
      (sampled(header + "oops") ++ caller(lookup.text)) -> Seq(CallStart("lookup"), Arguments("oops" + lookup.text), CallEnd(false)),
    )
    for (prefix, rejected) <- broken do
      val wire = prefix ++ lookup
      assertEquals(everySplit(wire, production.streaming), rejected ++ valid, prefix)
      assertEquals(everySplit(wire, production), rejected :+ Calls(Seq(ToolCall("lookup", ujson.Obj()))), prefix)
  }

  test("a truncated sampled opener after malformed arguments remains argument text") {
    val bad = "[TOOL_CALLS]lookup[ARGS]oops"
    val input = SampledText.opening(sampled(bad) ++ lookup, tokenizer)
    for length <- 1 until "[TOOL_CALLS]".length do
      val reader = production.streaming
      val pieces = reader.feed(input.slice(0, bad.length + length)) ++ reader.finish()
      assertEquals(combined(pieces), Seq(CallStart("lookup"), Arguments("oops" + lookup.text.take(length)), CallEnd(false)), length)
  }

  test("strict readers reject prose or an ordinary call spelling after a call, and only parallel accepts another sampled call") {
    for parallel <- Seq(false, true) do
      def reader = if parallel then production.parallel else production.automatic
      val first = lookup ++ sampled("\n")
      assertEquals(everySplit(first, reader), valid)
      for suffix <- Seq(sampled("Done."), caller(lookup.text), lookup) do
        val pieces = everySplit(first ++ suffix, reader)
        if parallel && suffix == lookup then assertEquals(pieces, valid ++ valid)
        else
          assertEquals(pieces.collect { case CallStart(name) => name }, Seq("lookup"), clues(parallel, suffix))
          assert(pieces.contains(CallEnd(false)), clues(parallel, suffix, pieces))
  }

  test("every byte split preserves reasoning, prose and consecutive calls") {
    val wire = "  Hi [THINK] 🐝[TOOL_CALLS]how?[/THINK] Zürich " + call + call + " Done!"
    val bytes = wire.getBytes(UTF_8)
    for split <- 0 to bytes.length do
      val utf8 = Utf8Assembler()
      val chunks = Seq(utf8.feed(bytes.take(split)), utf8.feed(bytes.drop(split)), utf8.flush())
      val reader = ResponseReader(template, true, tools).streaming
      val found = chunks.flatMap(reader.feed) ++ reader.finish()
      assertEquals(found.collect { case ResponseEvent.Reasoning(s) => s }.mkString, " 🐝[TOOL_CALLS]how?", split)
      assertEquals(found.collect { case ResponseEvent.Content(s) => s }.mkString, "  Hi  Zürich  Done!", split)
      assertEquals(found.collect { case ResponseEvent.CallStart(name) => name }, Seq("lookup", "lookup"), split)
      assertEquals(found.collect { case ResponseEvent.Arguments(s) => s }.mkString, args + args, split)
      assertEquals(found.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(true, true), split)
  }

  test("a split marker after malformed arguments still starts the next call") {
    val wire = "[TOOL_CALLS]lookup[ARGS]oops" + call
    for split <- wire.indices do
      val reader = ResponseReader(template, false, tools).streaming
      val found = reader.feed(wire.take(split)) ++ reader.feed(wire.drop(split)) ++ reader.finish()
      assertEquals(found.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false, true), split)
      assertEquals(found.collect { case ResponseEvent.Arguments(s) => s }.mkString, "oops" + args, split)
    val reader = ResponseReader(template, false, tools).streaming
    val cut = reader.feed("[TOOL_CALLS]lookup[ARGS]oops[TOOL_") ++ reader.finish()
    assertEquals(cut.collect { case ResponseEvent.Arguments(s) => s }.mkString, "oops[TOOL_")
  }

  test("the separator between parallel strict calls is not an answer") {
    val reader = ResponseReader(template, false, tools).parallel
    val found = reader.feed(call + "\n" + call) ++ reader.finish()
    assertEquals(found.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(true, true))
    assertEquals(found.collect { case ResponseEvent.Content(s) => s }.mkString, "")
  }

  test("a call without a name is incomplete, whole and streamed") {
    for stream <- Seq(false, true) do
      val reader = ResponseReader(template, false, tools, streamArguments = stream)
      val found = reader.feed("[TOOL_CALLS][ARGS]{}") ++ reader.finish()
      assertEquals(found.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false))
      assertEquals(found.collect { case ResponseEvent.Content(s) => s }.mkString, "[TOOL_CALLS][ARGS]{}")
      assertEquals(found.collect { case ResponseEvent.CallStart(n) => n }, Nil)
  }

  test("a sampled call marker ends an incomplete header, its ordinary spelling stays in bad arguments") {
    val marker = "[TOOL_CALLS]"
    def read(text: String, starts: Seq[Int]) =
      val chunk = SampledText(text, starts.map(i => SpecialToken(9, i, i + marker.length)).toVector)
      val reader = ResponseReader(template, false, tools, controls = Map(9 -> marker)).streaming
      reader.feed(chunk) ++ reader.finish()
    val first = marker + "broken"
    val found = read(first + call, Seq(0, first.length))
    assertEquals(found.collect { case ResponseEvent.CallStart(n) => n }, Seq("lookup"))
    assertEquals(found.collect { case ResponseEvent.Content(s) => s }.mkString, first)
    assertEquals(found.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false, true))
    val quoted = read(marker + "lookup[ARGS]oops" + call, Seq(0))
    assertEquals(quoted.collect { case ResponseEvent.Arguments(s) => s }.mkString, "oops" + call)
    assertEquals(quoted.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false))
  }

  test("a stream keeps whitespace between the arguments marker and the object") {
    val reader = ResponseReader(template, true, tools).streaming
    val text = " \t\n" + args
    val found = ("[TOOL_CALLS]lookup[ARGS]" + text).grouped(1).flatMap(reader.feed).toList ++ reader.finish()
    assertEquals(found.collect { case ResponseEvent.Arguments(s) => s }.mkString, text)
    assertEquals(found.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(true))
  }

  test("a new sampled call after an unfinished object starts a separate call outside a string") {
    val marker = "[TOOL_CALLS]"
    val broken = """{"q":"[TOOL_CALLS]","x":"""
    val text = marker + "broken[ARGS]" + broken + call
    val starts = text.indices.filter(i => text.startsWith(marker, i))
    val sampled = SampledText(text, starts.map(i => SpecialToken(9, i, i + marker.length)).toVector)
    for split <- 0 to text.length if split == text.length || !Character.isLowSurrogate(text(split)) do
      val reader = ResponseReader(template, false, tools, controls = Map(9 -> marker)).streaming
      val pieces = reader.feed(sampled.slice(0, split)) ++ reader.feed(sampled.slice(split, text.length)) ++ reader.finish()
      assertEquals(pieces.collect { case ResponseEvent.CallStart(name) => name }, Seq("broken", "lookup"), split)
      assertEquals(pieces.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false, true), split)
      assertEquals(pieces.collect { case ResponseEvent.Arguments(s) => s }.mkString, broken + args, split)
    val reader = ResponseReader(template, false, tools).streaming
    val cut = reader.feed(marker + "broken[ARGS]{" + "[TOOL_") ++ reader.finish()
    assertEquals(cut.collect { case ResponseEvent.Arguments(s) => s }.mkString, "{[TOOL_")
  }

  test("a strict call ending in the Tekken token for a brace and newline has no answer after it") {
    for split <- 0 to 2 do
      val reader = ResponseReader(template, false, tools).automatic
      val text = call + "\n"
      val found = reader.feed(text.dropRight(split)) ++ reader.feed(text.takeRight(split)) ++ reader.finish()
      assertEquals(found.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(true), split)
      assertEquals(found.collect { case ResponseEvent.Content(s) => s }.mkString, "", split)
  }
