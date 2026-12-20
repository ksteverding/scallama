package scallama.tokenizer

import scallama.{Chat, FinishReason}
import templates.Harmony
import HarmonySamples.{controls, ids, sampled, template}

class HarmonyFramingSuite extends munit.FunSuite:
  import Harmony.*
  private val h = Harmony.fromTemplate(None)
  private def reader(names: String*) = ResponseReader(h, false, names.map(n => ujson.Obj("name" -> n)), controls = controls)
  private def chunk(r: ResponseReader, tokens: (String, Boolean)*): Seq[Piece] = r.feed(sampled(tokens))
  private val finalHeader = Seq(Channel -> true, "final" -> false, Body -> true)
  private val next = Seq(Start -> true, "assistant" -> false) ++ finalHeader :+ ("later" -> false)

  test("a real call stop survives the callback where a longer offered name first diverges") {
    val first = Seq(Channel -> true, "commentary to=functions.look json" -> false, Body -> true, "{}" -> false, Call -> true)
    for tail <- Seq(Seq("X" -> false, Return -> true), Seq("suffix json" -> false, Body -> true, "{}" -> false, Call -> true)) do
      val r = reader("look", "look json" + Body + "{}" + Call + "suffix")
      val pieces = chunk(r, first*) ++ chunk(r, tail*) ++ r.finish()
      assertEquals(pieces, Seq(Piece.Calls(Seq(ToolCall("look", ujson.Obj())))))
  }

  test("the default text replay of a named Python opening needs a sampled call stop") {
    val r = ResponseReader(h, false, Seq(ujson.Obj("name" -> "python")), template(h.toolSyntax.get.opening(Some("python"))), controls = controls)
    assertEquals(Chat.said(r, "print('<|call|>')").toolCalls, Nil)
  }

  test("a sampled call stop cannot authenticate an all-text header") {
    val r = reader("lookup")
    val parts = chunk(r, (h.toolSyntax.get.opening(Some("lookup")) + "{}") -> false, Call -> true) ++ r.finish()
    assertEquals(parts.collect { case Piece.Calls(cs) => cs }.flatten, Nil)
  }

  test("a complete header must match its offered name and format") {
    val r = reader("lookup")
    val parts = chunk(r, Channel -> true, "commentary to=functions.lookup extra json" -> false,
      Body -> true, "{}" -> false, Call -> true) ++ r.finish()
    assertEquals(parts.collect { case Piece.Calls(cs) => cs }.flatten, Nil)
  }

  test("a delivered return ends the answer even when a sampled assistant frame follows") {
    val r = reader()
    val parts = chunk(r, (finalHeader ++ Seq("first" -> false, Return -> true) ++ next)*) ++ r.finish()
    assertEquals(parts.collect { case Piece.Content(s) => s }.mkString, "first")
  }

  test("a final channel keeps text-only stops and following assistant spellings through finish") {
    val r = ResponseReader(h, false, Nil, template(Channel + "final" + Body), controls = controls)
    val text = "first" + Call + next.map(_._1).mkString
    val parts = r.feed(text) ++ r.finish(FinishReason.Stop, Some(ids(Call)))
    assertEquals(parts.collect { case Piece.Content(s) => s }.mkString, text)
  }

  test("text-only replay with a consumed Python call stop keeps the entire source") {
    def python = ResponseReader(h, false, Seq(ujson.Obj("name" -> "python")), template(h.toolSyntax.get.opening(Some("python"))), controls = controls)
    val source = "print('<|call|>')"
    assertEquals(Chat.said(python, source, Some(ids(Call))).toolCalls, Seq(ToolCall("python", ujson.Obj("code" -> source))))
    assertEquals(Chat.said(python, source, Some(ids(Return))).toolCalls, Nil)
  }

  test("consumed, delivered, ordinary and missing stops follow the finishing table") {
    val function = template(h.toolSyntax.get.opening(Some("lookup")))
    val completed = Piece.Calls(Seq(ToolCall("lookup", ujson.Obj())))
    val incomplete = Piece.CallEnd(false)
    for stop <- Seq(Call, Return, End, EndText); inCall <- Seq(false, true) do
      val open = if inCall then function else sampled(finalHeader)
      def fresh = ResponseReader(h, false, Seq(ujson.Obj("name" -> "lookup")), open, controls = controls)
      val body = if inCall then "{}" else "first"
      def closed(call: Boolean): Seq[Piece] = if inCall then Seq(if call then completed else incomplete) else Seq(Piece.Content(body))

      val consumed = fresh
      assertEquals(consumed.feed(body) ++ consumed.finish(stoppedBy = Some(ids(stop))), closed(stop == Call))
      assertEquals(consumed.feed(sampled(next)), Nil)

      val delivered = fresh
      val after = if stop == Call || stop == End then Seq(Piece.Content("later")) else Nil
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
        assertEquals(literal.feed(ordinary) ++ finish(literal), if inCall then Seq(incomplete) else Seq(Piece.Content(ordinary)))
        val afterStop = fresh
        assertEquals(afterStop.feed(body) ++ chunk(afterStop, stop -> true) ++ finish(afterStop), closed(stop == Call))
  }

  test("a recipient and its complete ordered header require the precise special IDs") {
    val call = Seq(Piece.Calls(Seq(ToolCall("lookup", ujson.Obj()))))
    for first <- Seq(false, true) do
      val to = " to=functions.lookup" -> false
      val channel = Seq(Channel -> true, "commentary" -> false)
      val order = if first then to +: channel else channel :+ to
      val header = Seq(Start -> true, "assistant" -> false) ++ order ++
        Seq(" " -> false, Constrain -> true, "json" -> false, Body -> true, "{}" -> false, Call -> true)
      def calls(input: SampledText) =
        val r = reader("lookup")
        (r.feed(input) ++ r.finish()).collect { case p: Piece.Calls => p }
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
    assertEquals(broken, Seq(Piece.CallEnd(false)))
    assertEquals(chunk(r, (Start + "assistant") -> false, Channel -> true, "final" -> false, Body -> true, "hidden" -> false, End -> true), Nil)
    assertEquals(r.feed(sampled(next)) ++ r.finish(), Seq(Piece.Content("later")))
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
    assertEquals(r.feed("""{"a":[[{}]]}""") ++ r.finish(stoppedBy = Some(ids(Call))), Seq(Piece.CallEnd(false)))
  }
