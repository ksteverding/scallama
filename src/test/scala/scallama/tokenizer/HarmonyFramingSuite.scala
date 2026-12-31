package scallama.tokenizer

import scallama.{Chat, FinishReason}
import templates.Harmony
import HarmonySamples.{controls, ids, sampled, template}

class HarmonyFramingSuite extends munit.FunSuite:
  import Harmony.*
  private val h = Harmony.fromTemplate(None)
  private def reader(names: String*) = ResponseReader(h, false, names.map(n => ujson.Obj("name" -> n)), controls = controls)
  private def chunk(r: ResponseReader, tokens: (String, Boolean)*): Seq[ResponseEvent] = r.feed(sampled(tokens))
  private val finalHeader = Seq(Channel -> true, "final" -> false, Body -> true)
  private val next = Seq(Start -> true, "assistant" -> false) ++ finalHeader :+ ("later" -> false)

  private def combined(pieces: Seq[ResponseEvent]): Seq[ResponseEvent] =
    pieces.foldLeft(Vector.empty[ResponseEvent]) { (out, piece) =>
      (out.lastOption, piece) match
        case (Some(ResponseEvent.Content(a)), ResponseEvent.Content(b)) => out.init :+ ResponseEvent.Content(a + b)
        case (Some(ResponseEvent.Commentary(a)), ResponseEvent.Commentary(b)) => out.init :+ ResponseEvent.Commentary(a + b)
        case (Some(ResponseEvent.Reasoning(a)), ResponseEvent.Reasoning(b)) => out.init :+ ResponseEvent.Reasoning(a + b)
        case _ => out :+ piece
    }

  private def everyCut(input: SampledText, make: () => ResponseReader): Seq[ResponseEvent] =
    val whole = make()
    val expected = combined(whole.feed(input) ++ whole.finish())
    for at <- 0 to input.text.length do
      val r = make()
      val pieces = r.feed(input.slice(0, at)) ++ r.feed(input.slice(at, input.text.length)) ++ r.finish()
      assertEquals(combined(pieces), expected, s"cut at $at")
    expected

  test("a real call stop survives the callback where a longer offered name first diverges") {
    val first = Seq(Channel -> true, "commentary to=functions.look json" -> false, Body -> true, "{}" -> false, Call -> true)
    for tail <- Seq(Seq("X" -> false, Return -> true), Seq("suffix json" -> false, Body -> true, "{}" -> false, Call -> true)) do
      val r = reader("look", "look json" + Body + "{}" + Call + "suffix")
      val pieces = chunk(r, first*) ++ chunk(r, tail*) ++ r.finish()
      assertEquals(pieces, Seq(ResponseEvent.Calls(Seq(ToolCall("look", ujson.Obj())))))
  }

  test("the default text replay of a named Python opening needs a sampled call stop") {
    val r = ResponseReader(h, false, Seq(ujson.Obj("name" -> "python")), template(h.toolSyntax.get.opening(Some("python"))), controls = controls)
    assertEquals(Chat.said(r, "print('<|call|>')").toolCalls, Nil)
  }

  test("a sampled call stop cannot authenticate an all-text header") {
    val r = reader("lookup")
    val parts = chunk(r, (h.toolSyntax.get.opening(Some("lookup")) + "{}") -> false, Call -> true) ++ r.finish()
    assertEquals(parts.collect { case ResponseEvent.Calls(cs) => cs }.flatten, Nil)
  }

  test("a complete header must match its offered name and format") {
    val r = reader("lookup")
    val parts = chunk(r, Channel -> true, "commentary to=functions.lookup extra json" -> false,
      Body -> true, "{}" -> false, Call -> true) ++ r.finish()
    assertEquals(parts.collect { case ResponseEvent.Calls(cs) => cs }.flatten, Nil)
  }

  test("a delivered return ends the answer even when a sampled assistant frame follows") {
    val r = reader()
    val parts = chunk(r, (finalHeader ++ Seq("first" -> false, Return -> true) ++ next)*) ++ r.finish()
    assertEquals(parts.collect { case ResponseEvent.Content(s) => s }.mkString, "first")
  }

  test("a final channel keeps text-only stops and following assistant spellings through finish") {
    val r = ResponseReader(h, false, Nil, template(Channel + "final" + Body), controls = controls)
    val text = "first" + Call + next.map(_._1).mkString
    val parts = r.feed(text) ++ r.finish(FinishReason.Stop, Some(ids(Call)))
    assertEquals(parts.collect { case ResponseEvent.Content(s) => s }.mkString, text)
  }

  test("text-only replay with a consumed Python call stop keeps the entire source") {
    def python = ResponseReader(h, false, Seq(ujson.Obj("name" -> "python")), template(h.toolSyntax.get.opening(Some("python"))), controls = controls)
    val source = "print('<|call|>')"
    assertEquals(Chat.said(python, source, Some(ids(Call))).toolCalls, Seq(ToolCall("python", ujson.Obj("code" -> source))))
    assertEquals(Chat.said(python, source, Some(ids(Return))).toolCalls, Nil)
  }

  test("consumed, delivered, ordinary and missing stops follow the finishing table") {
    val function = template(h.toolSyntax.get.opening(Some("lookup")))
    val completed = ResponseEvent.Calls(Seq(ToolCall("lookup", ujson.Obj())))
    val incomplete = ResponseEvent.CallEnd(false)
    for stop <- Seq(Call, Return, End, EndText); inCall <- Seq(false, true) do
      val open = if inCall then function else sampled(finalHeader)
      def fresh = ResponseReader(h, false, Seq(ujson.Obj("name" -> "lookup")), open, controls = controls)
      val body = if inCall then "{}" else "first"
      def closed(call: Boolean): Seq[ResponseEvent] = if inCall then Seq(if call then completed else incomplete) else Seq(ResponseEvent.Content(body))

      val consumed = fresh
      assertEquals(consumed.feed(body) ++ consumed.finish(stoppedBy = Some(ids(stop))), closed(stop == Call))
      assertEquals(consumed.feed(sampled(next)), Nil)

      val delivered = fresh
      val after = if stop == Call || stop == End then Seq(ResponseEvent.Content("later")) else Nil
      assertEquals(delivered.feed(body) ++ chunk(delivered, stop -> true) ++ delivered.feed(sampled(next)) ++ delivered.finish(),
        closed(stop == Call) ++ after)

      for ending <- Seq("stop", "length", "context", "cancel") do
        def finish(r: ResponseReader) = ending match
          case "length" => r.finish(FinishReason.Length)
          case "context" => r.finish(FinishReason.Context)
          case "cancel" => r.cancel()
          case _ => r.finish()
        val before = fresh
        assertEquals(before.feed(body) ++ finish(before), closed(false))
        val literal = fresh
        val ordinary = body + stop + next.map(_._1).mkString
        assertEquals(literal.feed(ordinary) ++ finish(literal), if inCall then Seq(incomplete) else Seq(ResponseEvent.Content(ordinary)))
        val afterStop = fresh
        assertEquals(afterStop.feed(body) ++ chunk(afterStop, stop -> true) ++ finish(afterStop), closed(stop == Call))
  }

  test("a recipient and its complete ordered header require the precise special IDs") {
    val call = Seq(ResponseEvent.Calls(Seq(ToolCall("lookup", ujson.Obj()))))
    for first <- Seq(false, true) do
      val to = " to=functions.lookup" -> false
      val channel = Seq(Channel -> true, "commentary" -> false)
      val order = if first then to +: channel else channel :+ to
      val header = Seq(Start -> true, "assistant" -> false) ++ order ++
        Seq(" " -> false, Constrain -> true, "json" -> false, Body -> true, "{}" -> false, Call -> true)
      def calls(input: SampledText) =
        val r = reader("lookup")
        (r.feed(input) ++ r.finish()).collect { case p: ResponseEvent.Calls => p }
      assertEquals(calls(sampled(header)), call)
      for i <- header.indices if header(i)._2 do
        assertEquals(calls(sampled(header.updated(i, header(i)._1 -> false))), Nil, s"$first/${header(i)}")
      val text = sampled(header)
      // Same characters, different special vocabulary entry, even in the function name.
      for token <- text.specials do
        assertEquals(calls(SampledText(text.text, text.specials.map(t => if t == token then t.copy(id = 1001) else t))), Nil)
      val at = text.text.indexOf("lookup")
      assertEquals(calls(SampledText(text.text, (text.specials :+ SpecialToken(1001, at, at + 6)).sortBy(_.from))), Nil)
  }

  test("an invalid or unfinished header cannot restart inside itself") {
    val r = reader("lookup")
    val call = template(Start + "assistant" + h.toolSyntax.get.opening(Some("lookup")) + "{}" + Call)
    assertEquals(chunk(r, Channel -> true, "commentary" -> false) ++ r.feed(call) ++ r.finish(), Nil)
  }

  test("a sampled stop inside an unfinished JSON string rejects that call and an ordinary start cannot open the next") {
    val r = reader("lookup")
    val input = template(h.toolSyntax.get.opening(Some("lookup")))
    val broken = r.feed(input) ++ chunk(r, "{\"x\":\"" -> false, Call -> true)
    assertEquals(broken, Seq(ResponseEvent.CallStart("lookup"), ResponseEvent.Arguments("{\"x\":\""), ResponseEvent.CallEnd(false)))
    assertEquals(chunk(r, (Start + "assistant") -> false, Channel -> true, "final" -> false, Body -> true, "hidden" -> false, End -> true), Nil)
    assertEquals(r.feed(sampled(next)) ++ r.finish(), Seq(ResponseEvent.Content("later")))
  }

  test("the offered native Python recipient and the publisher's functions.python are distinct") {
    for publisher <- Seq(false, true) do
      val h = Harmony.fromTemplate(Option.when(publisher)("to=assistant" + Channel + "commentary"))
      val r = ResponseReader(h, false, Seq(ujson.Obj("name" -> "python")), controls = controls)
      val wrong = if publisher then Channel + "analysis to=python code" + Body + "print(1)"
        else " to=functions.python" + Channel + "commentary json" + Body + "{}"
      assertEquals(r.feed(template(wrong + Call)) ++ r.finish(), Nil)
  }

  test("a complete native call beyond the configured depth ends as invalid") {
    val limited = scallama.ServingLimits.resolve().copy(jsonDepth = 3)
    val r = scallama.Preparation.during(limited, 0) {
      ResponseReader(h, false, Seq(ujson.Obj("name" -> "lookup")), template(h.toolSyntax.get.opening(Some("lookup"))), controls = controls)
    }
    assertEquals(r.feed("""{"a":[[{}]]}""") ++ r.finish(stoppedBy = Some(ids(Call))),
      Seq(ResponseEvent.CallStart("lookup"), ResponseEvent.Arguments("""{"a":[[{}]]}"""), ResponseEvent.CallEnd(false)))
  }

  test("a call of a function that was not offered reaches the client, also when its arguments are no JSON") {
    // What gpt-oss:20b wrote in a session of Codex, which offers no apply_patch: line breaks inside the string.
    for (body, pieces) <- Seq(
        """{"patch":"x"}""" -> Seq(ResponseEvent.Calls(Seq(ToolCall("apply_patch", ujson.Obj("patch" -> "x"))))),
        "{\"patch\":\"*** Begin Patch\n*** End Patch\"}" ->
          Seq(ResponseEvent.CallStart("apply_patch"), ResponseEvent.Arguments("{\"patch\":\"*** Begin Patch\n*** End Patch\"}"), ResponseEvent.CallEnd(false)),
      ) do
      val r = reader("exec_command")
      val parts = chunk(r, Channel -> true, "commentary to=functions.apply_patch " -> false, Constrain -> true, "json" -> false,
        Body -> true, body -> false, Call -> true) ++ r.finish()
      assertEquals(parts, pieces)
  }

  test("a recipient makes a call also in the analysis channel, without its prefix or without its format") {
    val call = Seq(ResponseEvent.Calls(Seq(ToolCall("exec_command", ujson.Obj("cmd" -> "make")))))
    def constrained(before: String) = Seq(before -> false, Constrain -> true, "json" -> false)
    for header <- Seq(
        Seq("commentary to=functions.exec_command" -> false),
        Seq("commentary to=functions.exec_command code" -> false),
        constrained("commentary to=functions.exec_command"),
        constrained("analysis to=functions.exec_command "),
        constrained("commentary to=exec_command ")) do
      val r = reader("exec_command")
      val parts = chunk(r, ((Channel -> true) +: header) ++ Seq(Body -> true, """{"cmd":"make"}""" -> false, Call -> true)*) ++ r.finish()
      assertEquals(parts, call, header.toString)
  }

  test("GPT-OSS's own Python reaches the client also where it was not offered") {
    for (header, body) <- Seq("analysis to=python code" -> "print(4)", "commentary to=functions.python json" -> """{"code":"print(4)"}""") do
      val r = reader("exec_command")
      val parts = chunk(r, Channel -> true, header -> false, Body -> true, body -> false, Call -> true) ++ r.finish()
      assertEquals(parts, Seq(ResponseEvent.Calls(Seq(ToolCall("python", ujson.Obj("code" -> "print(4)"))))), header)
    val r = reader()
    assertEquals(chunk(r, Channel -> true, "analysis to=python code" -> false, Body -> true, "print(4)" -> false, Call -> true) ++ r.finish(), Nil)
  }

  test("code recipients that name a function reach the client as a call as written") {
    for (header, name, body) <- Seq(
        ("analysis to=container.exec code", "container.exec", """{"cmd":"make"}"""),
        ("commentary to=browser.search code", "browser.search", """{"query":"Bern"}""")) do
      val wire = sampled(Seq(Start -> true, "assistant" -> false, Channel -> true, header -> false,
        Body -> true, body -> false, Call -> true))
      assertEquals(everyCut(wire, () => reader("exec_command")),
        Seq(ResponseEvent.Calls(Seq(ToolCall(name, ujson.read(body))))), header)
    val raw = "print(4)"
    val wire = sampled(Seq(Start -> true, "assistant" -> false, Channel -> true, "analysis to=container.exec code" -> false,
      Body -> true, raw -> false, Call -> true))
    assertEquals(everyCut(wire, () => reader("exec_command")),
      Seq(ResponseEvent.CallStart("container.exec"), ResponseEvent.Arguments(raw), ResponseEvent.CallEnd(false)))
  }

  test("a recipient in the final channel reaches the client as text") {
    for header <- Seq(
        Seq(Channel -> true, "final to=functions.lookup json" -> false),
        Seq(" to=functions.lookup" -> false, Channel -> true, "final json" -> false)) do
      val wire = sampled(Seq(Start -> true, "assistant" -> false) ++ header ++
        Seq(Body -> true, "the answer" -> false, Return -> true))
      assertEquals(everyCut(wire, () => reader("lookup")), Seq(ResponseEvent.Content("the answer")), header.toString)
  }

  test("a recipient without a function name reaches the client as its channel's text") {
    for (channel, expected) <- Seq(
        "analysis" -> Seq(ResponseEvent.Reasoning("kept")),
        "commentary" -> Seq(ResponseEvent.Commentary("kept")),
        "final" -> Seq(ResponseEvent.Content("kept"))) do
      for header <- Seq(
          Seq(Channel -> true, s"$channel to=functions. json" -> false),
          Seq(" to=functions." -> false, Channel -> true, s"$channel json" -> false)) do
        val wire = sampled(Seq(Start -> true, "assistant" -> false) ++ header ++
          Seq(Body -> true, "kept" -> false, Return -> true))
        assertEquals(everyCut(wire, () => reader("lookup")), expected, s"$channel/$header")
  }

  test("a function in the analysis channel ended by end leaves a following proper call as the answer's call") {
    val first = """{"cmd":"first"}"""
    val second = """{"cmd":"second"}"""
    val wire = sampled(Seq(Start -> true, "assistant" -> false, Channel -> true, "analysis to=functions.exec_command" -> false,
      Body -> true, first -> false, End -> true, Start -> true, "assistant" -> false, Channel -> true,
      "commentary to=functions.exec_command " -> false, Constrain -> true, "json" -> false, Body -> true, second -> false, Call -> true))
    assertEquals(everyCut(wire, () => reader("exec_command")),
      Seq(ResponseEvent.Reasoning(first), ResponseEvent.Calls(Seq(ToolCall("exec_command", ujson.read(second))))))
  }
