package scallama.tokenizer

import templates.Mistral

class MistralRecoverySuite extends munit.FunSuite:
  import ResponseEvent.*

  private val template = Mistral(Mistral.Generation.V7)
  private val tools = Seq(ujson.Obj("name" -> "f"), ujson.Obj("name" -> "g"))
  private val marker = "[TOOL_CALLS]"
  private val call = marker + "g[ARGS]{}"
  private val streamed = Seq(CallStart("g"), Arguments("{}"), CallEnd(true))
  private val whole = Seq(Calls(Seq(ToolCall("g", ujson.Obj()))))
  private def reader = ResponseReader(template, false, tools, controls = Map(7 -> marker))

  private def sampled(text: String, starts: Int*): SampledText =
    SampledText(text, starts.iterator.map(at => SpecialToken(7, at, at + marker.length)).toVector)

  // Delivery can split adjacent text or argument deltas without changing any call boundary.
  private def combined(pieces: Seq[ResponseEvent]): Seq[ResponseEvent] =
    pieces.foldLeft(Vector.empty[ResponseEvent]) { (out, piece) =>
      (out.lastOption, piece) match
        case (Some(Content(a)), Content(b))     => out.init :+ Content(a + b)
        case (Some(Arguments(a)), Arguments(b)) => out.init :+ Arguments(a + b)
        case _ => out :+ piece
    }

  private def everySplit(input: SampledText, fresh: => ResponseReader, expected: Seq[ResponseEvent]): Unit =
    for at <- 0 to input.text.length do
      val r = fresh
      val pieces = r.feed(input.slice(0, at)) ++ r.feed(input.slice(at, input.text.length)) ++ r.finish()
      assertEquals(combined(pieces), expected, clues(input, at))

  private def recovers(prefix: String, rejected: Seq[ResponseEvent]): Unit =
    val input = sampled(prefix + call, 0, prefix.length)
    everySplit(input, reader, rejected ++ whole)
    everySplit(input, reader.streaming, rejected ++ streamed)

  test("an empty name never announces a call"):
    val empty = marker + "[ARGS]{}"
    recovers(empty, Seq(Content(empty), CallEnd(false)))

  test("a second sampled opener ends an unfinished name"):
    val broken = marker + "f"
    recovers(broken, Seq(Content(broken), CallEnd(false)))

  test("an overlong unfinished name is released while the response is still arriving"):
    val r = reader.streaming
    val name = "a" * 256
    val early = r.feed(sampled(marker, 0)) ++ name.grouped(1).flatMap(r.feed)
    assertEquals(early.collect { case Content(s) => s }.mkString, marker + name)
    assertEquals(early.count(_ == CallEnd(false)), 1)
    assertEquals(combined(r.feed(sampled(call, 0)) ++ r.finish()), streamed)

  test("a sampled opener survives every split after malformed arguments"):
    recovers(marker + "f[ARGS]oops", Seq(CallStart("f"), Arguments("oops"), CallEnd(false)))

  test("an ordinary spelling of the opener stays in the malformed arguments"):
    val bad = "oops" + call
    recovers(marker + "f[ARGS]" + bad, Seq(CallStart("f"), Arguments(bad), CallEnd(false)))

  test("only a parallel choice accepts a second sampled call and neither accepts trailing prose"):
    val first = call + "\n"
    for parallel <- Seq(false, true) do
      def fresh = if parallel then reader.parallel else reader.automatic
      everySplit(sampled(first, 0), fresh, streamed)
      for suffix <- Seq("Done.", call) do
        everySplit(sampled(first + suffix, 0), fresh, streamed ++ Seq(CallEnd(false), Content(suffix)))
      val second = if parallel then streamed else Seq(CallEnd(false), Content(call))
      everySplit(sampled(first + call, 0, first.length), fresh, streamed ++ second)
