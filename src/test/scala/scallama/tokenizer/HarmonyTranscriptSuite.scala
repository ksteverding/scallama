package scallama.tokenizer

import java.nio.charset.StandardCharsets.UTF_8
import scallama.{CompletionRequest, Encoded, FinishReason, Fixtures, GptOssFixture, Job, Metrics, Prompt, PromptEncoder}
import templates.Harmony

class HarmonyTranscriptSuite extends GptOssFixture:
  import Fixtures.ok
  import Harmony.*

  /** Combine adjacent deltas of the same text field. Keep their order relative to calls
    * and invalid-call events, which cannot be combined or moved across callback splits.
    */
  private def events(pieces: Seq[ResponseEvent]): Seq[ResponseEvent] =
    pieces.foldLeft(Vector.empty[ResponseEvent]) { (out, piece) =>
      (out.lastOption, piece) match
        case (Some(ResponseEvent.Content(a)), ResponseEvent.Content(b)) => out.init :+ ResponseEvent.Content(a + b)
        case (Some(ResponseEvent.Commentary(a)), ResponseEvent.Commentary(b)) => out.init :+ ResponseEvent.Commentary(a + b)
        case (Some(ResponseEvent.Reasoning(a)), ResponseEvent.Reasoning(b)) => out.init :+ ResponseEvent.Reasoning(a + b)
        case _ => out :+ piece
    }

  test("sampled text slices require both endpoints to be Unicode character boundaries") {
    val text = SampledText("a📎b")
    assertEquals(text.slice(1, 3).text, "📎")
    intercept[IllegalArgumentException](text.slice(0, 2))
    intercept[IllegalArgumentException](text.slice(2, 4))
  }

  test("sampled transcripts keep their calls and ordered text at every byte and token boundary") {
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      val h = Harmony.fromTemplate(None)
      val encoder = PromptEncoder("oss", tok, Some(h), None, None, false, 0)
      def mark(s: String) = Vector(tok.specialToken(s).get)
      def words(s: String) = tok.encode(s, parseSpecial = false).toVector
      def frame(channel: String) = mark(Start) ++ words("assistant") ++ mark(Channel) ++ words(channel) ++ mark(Body)
      val markers = " 📎é" + frameTokens.mkString + " 東京"
      val python = "print('" + markers + "')"
      val code = ToolCall("python", ujson.Obj("code" -> python))

      for first <- Seq(false, true); constrained <- Seq(false, true) do
        val format = (if constrained then mark(Constrain) else Vector.empty) ++ words("json") ++ mark(Body)
        val nameSuffix = (if first then Channel + "commentary " else " ") + (if constrained then Constrain else "") + "json" + Body
        val names = Seq("look", "look" + nameSuffix + "{}" + Call + "suffix" + markers)
        for catalog <- Seq(names, names.reverse); name <- names do
          val chat = Prompt.Chat(Nil, tools = (catalog :+ "python").map(n => ujson.Obj("name" -> n)))
          val call = ToolCall(name, ujson.Obj("city" -> markers))
          val header = if first then words(" to=functions." + name) ++ mark(Channel) ++ words("commentary ")
            else mark(Channel) ++ words("commentary to=functions." + name + " ")
          val ids = frame("analysis") ++ words(markers) ++ mark(End) ++ frame("commentary") ++ words(markers) ++ mark(End) ++
            mark(Start) ++ words("assistant") ++ header ++ format ++ words(call.argumentsJson) ++ mark(Call) ++
            mark(Start) ++ words("assistant") ++ mark(Channel) ++ words("analysis to=python code") ++ mark(Body) ++ words(python) ++ mark(Call) ++
            frame("final") ++ words(markers) ++ mark(Return)
          val expected = Seq(ResponseEvent.Reasoning(markers), ResponseEvent.Commentary(markers), ResponseEvent.Calls(Seq(call)), ResponseEvent.Calls(Seq(code)), ResponseEvent.Content(markers))

          val live = encoder.reader(chat)
          val early = Vector.newBuilder[ResponseEvent]
          val job = Job(CompletionRequest(chat, pastEnd = true), Encoded(Array.empty, Nil), live.sink(p => { early += p; () }), Metrics(), tok)
          ids.foreach { id =>
            assert(!job.accept(id))
            job.deliver()
          }
          job.flush()
          job.finish(FinishReason.Length)
          val result = job.result.join().ok
          assertEquals(result.specials.map(_.id), ids.filter(tok.isSpecial))
          val reference = events(encoder.reader(chat).replay(result))
          assertEquals(reference, expected)
          assertEquals(events(early.result() ++ live.finish(result)), reference)

          val sampled = result.sampled
          val bytes = sampled.text.getBytes(UTF_8)
          val tokenEnds = ids.scanLeft(0)(_ + tok.bytes(_).length).toSet
          assertEquals(tokenEnds.max, bytes.length)
          val eachByte = encoder.reader(chat)
          val assembly = Utf8Assembler()
          val offsets = bytes.iterator.map(b => assembly.feed(Array(b)).length).scanLeft(0)(_ + _).toVector
          val tiny = offsets.zip(offsets.tail).flatMap((from, until) => eachByte.feed(sampled.slice(from, until)))
          assertEquals(events(tiny ++ eachByte.finish(result)), reference)

          for at <- 0 to bytes.length do
            val decoder = Utf8Assembler()
            val prefix = decoder.feed(bytes.take(at))
            val suffix = decoder.feed(bytes.drop(at))
            assertEquals(prefix + suffix, result.text)
            val r = encoder.reader(chat)
            val pieces = r.feed(sampled.slice(0, prefix.length)) ++ r.feed(sampled.slice(prefix.length, result.text.length)) ++ r.finish(result)
            assertEquals(events(pieces), reference, s"recipientFirst=$first constrained=$constrained name=$name byte=$at tokenBoundary=${tokenEnds(at)}")
    }
  }
