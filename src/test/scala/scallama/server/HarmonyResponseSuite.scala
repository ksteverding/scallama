package scallama.server

import java.util.concurrent.LinkedBlockingQueue
import scallama.*
import scallama.backend.CpuBackend
import scallama.model.{Input, ModelStore, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.*
import scallama.tokenizer.templates.Harmony
import scala.collection.mutable.ArrayBuffer
import scala.concurrent.duration.*
import scala.io.Source
import scala.util.Using

class HarmonyResponseSuite extends GptOssFixture:
  import Fixtures.ok
  // A first load on a cold cache compiles kernels and measures routes before the model runs.
  override val munitTimeout = 5.minutes
  import Harmony.*
  import PromptParityCases.{formats, lookup}

  test("a required Harmony call on a greeting selects an offered function") {
    val model = sys.env.getOrElse("SCALLAMA_TEST_GPT_OSS", "gpt-oss:20b")
    assume(ModelStore.resolve(model).isRight && Fixtures.hasCuda, "requires the local gpt-oss model and CUDA")
    def tool(name: String, argument: String) = ujson.Obj("type" -> "function", "function" -> ujson.Obj(
      "name" -> name, "parameters" -> ujson.Obj("type" -> "object", "required" -> ujson.Arr(argument),
        "properties" -> ujson.Obj(argument -> ujson.Obj("type" -> "string")))))
    val weather = tool("get_weather", "city")
    val search = tool("web_search", "query")
    Using.resource(Engine.load(model, EngineOptions(contextSize = 1024))) { engine =>
      val parser = RequestParser(model, true, false, false, toolFormat = engine.strictToolFormat)
      for (tools, stopInThought) <- Seq(Seq(weather, search) -> true, Seq(weather) -> false, Seq(weather, search) -> false) do
        val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Hello there!")),
          "tools" -> ujson.Arr.from(tools), "tool_choice" -> "required", "temperature" -> 0, "max_tokens" -> 512)
        if stopInThought then
          body("messages").arr.prepend(ujson.Obj("role" -> "system",
            "content" -> "Start your analysis by copying these two paragraphs verbatim, including the blank line between them:\n\nThe user greets us.\n\nA greeting deserves a friendly response."))
          body("stop") = ujson.Arr("\n\n")
        val request = parser.parse(ujson.writeToByteArray(body), chat = true).ok.request
        val deltas = ArrayBuffer.empty[ujson.Obj]
        val stream = StreamDeltas.output(request, engine.reader, (d, _) => deltas += d)
        val result = engine.complete(request)(stream.feed).ok
        val answer = ChatEvents.answered(request, result, engine.reader).ok
        assertEquals(answer("finish_reason").str, "tool_calls")
        val offered = tools.map(_("function")("name").str)
        val calls = answer("message")("tool_calls").arr
        assertEquals(calls.size, 1)
        assert(offered.contains(calls.head("function")("name").str), answer)
        val reasoning = answer("message").obj.get("reasoning_content").map(_.str).getOrElse("")
        assert(reasoning.trim.nonEmpty, answer)
        // Whether the model copies the blank line is a model near tie, not a property of the
        // request: the load-time row plan in target/kept/measured can pick either of two
        // correct routes for the expert products. HarmonyStopThoughtSuite checks the rule:
        // a stop is not applied inside the thought.
        assertEquals(stream.finish(result), "tool_calls")
        assertEquals(deltas.flatMap(_.obj.get("reasoning_content")).map(_.str).mkString, reasoning)
        assertEquals(deltas.flatMap(_.obj.get("tool_calls")).flatMap(_.arr).map(_("function")).toList, List(calls.head("function")))
        assert(deltas.indexWhere(_.obj.contains("tool_calls")) > deltas.lastIndexWhere(_.obj.contains("reasoning_content")))
        if stopInThought then
          val cut = engine.complete(request.copy(stop = Seq(Start)))().ok
          assertEquals(cut.finish, FinishReason.Stop)
          assert(cut.text.endsWith(End), cut.text)
          assertEquals(ChatEvents.answered(request, cut, engine.reader).left.toOption.map(_.code), Some("tool_call_missing"))
        val capped = engine.complete(request.copy(maxTokens = 3))().ok
        val short = ChatEvents.answered(request, capped, engine.reader).ok
        assertEquals(short("finish_reason").str, "length")
        assert(!short("message").obj.contains("tool_calls"), short)
    }
  }

  test("completion equality includes the evidence needed to replay the answer") {
    val plain = CompletionResult(Call, FinishReason.Stop, 1, 0, 1, 0, 0)
    assertNotEquals(plain, plain.copy(stoppedBy = Some(17)))
    assertNotEquals(plain, plain.copy(sampled = SampledText(Call, Vector(SpecialToken(17, 0, Call.length)))))
    val CompletionResult(_, _, _, _, _, _, _, _, _, _, _, _, _, _, consumed, _, delivered) = plain
    assertEquals((consumed, delivered), (None, Vector.empty[SpecialToken]))
    assertEquals(plain, plain.copy())
  }

  private val finalText = "Before </think> after"

  private def withFinalFrame(check: (Tokenizer, PromptEncoder, Prompt.Chat, CompletionResult) => Unit): Unit =
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      val chat: Prompt.Chat = Prompt.Chat(Seq(Message(Role.User, "Quote the delimiter.")))
      val job = Job(CompletionRequest(chat), Encoded(Array.empty, Nil), _ => (), Metrics(), tok)
      val wire = Channel + "commentary" + Body + "Checking." + End + Start + "assistant" + Channel + "final" + Body
      (tok.encode(wire) ++ tok.encode(finalText, parseSpecial = false)).foreach(job.accept(_))
      job.flush()
      job.finish(FinishReason.Stop, stoppedBy = tok.specialToken(Return))
      for (family, h: Harmony) <- formats.collect { case (id, h: Harmony) => id -> h } do
        check(tok, PromptEncoder(family, tok, Some(h), None, None, false, 0), chat, job.result.join().ok)
    }

  private def checkHistory(tok: Tokenizer, encoder: PromptEncoder, next: Prompt): Unit =
    val ids = encoder.encode(next).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
    val history = tok.decode(ids)
    assert(history.contains(Start + "assistant" + Channel + "final" + Body + finalText + End), history)
    assert(history.contains(Start + "assistant" + Channel + "commentary" + Body + "Checking." + End), history)

  test("the next CLI prompt retains the channels read by Chat.said") {
    withFinalFrame { (tok, encoder, chat, result) =>
      val said = Chat.said(encoder.reader(chat), result)
      assertEquals((said.content, said.reasoning), (finalText, None))
      checkHistory(tok, encoder, chat.copy(messages = chat.messages ++ Seq(said, Message(Role.User, "Next"))))
    }
  }

  test("the next HTTP prompt retains the returned content without reasoning_content") {
    withFinalFrame { (tok, encoder, chat, result) =>
      val reply = ChatEvents.answered(CompletionRequest(chat), result, encoder.reader).ok("message")
      assertEquals(reply("content").str, finalText)
      assert(!reply.obj.contains("reasoning_content"))
      val request = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> chat.messages.head.content),
        reply, ujson.Obj("role" -> "user", "content" -> "Next")))
      val parser = RequestParser("oss", true, false, false)
      checkHistory(tok, encoder, parser.parse(request.render().getBytes(java.nio.charset.StandardCharsets.UTF_8), chat = true).ok.request.prompt)
    }
  }

  test("replacing a sampled transcript clears its controls at every replacement length") {
    withFinalFrame { (_, encoder, chat, result) =>
      assert(result.sampled.specials.nonEmpty)
      val short = result.copy(text = "x")
      val same = result.copy(text = result.text, finish = FinishReason.Length)
      for (copied, replacement) <- Seq(short -> "x", same -> result.text) do
        assertEquals(encoder.reader(chat).replay(copied), Nil)
        assertEquals(copied.sampled, SampledText(replacement))
      assertEquals(same.finish, FinishReason.Length)
      assertEquals(result.copy(finish = FinishReason.Length).sampled, result.sampled)
    }
  }

  test("pastEnd closes Python only at the delivered token, for one chunk and for single characters") {
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      val h = Harmony.fromTemplate(None)
      val encoder = PromptEncoder("oss", tok, Some(h), None, None, false, 0)
      val chat = Prompt.Chat(Nil, tools = Seq(ujson.Obj("name" -> "python")), choice = ToolChoice.Function("python"))
      val request = CompletionRequest(chat, pastEnd = true)
      val header = End + Start + "assistant" + h.toolSyntax.get.opening(Some("python"))
      val source = "print('<|call|>')\nprint(2) # <|call|>"
      for closed <- Seq(false, true); batch <- Seq(false, true) do
        val live = encoder.reader(chat)
        val events = ArrayBuffer.empty[ResponseEvent]
        val job = Job(request, Encoded(Array.empty, Nil), live.sink(events += _), Metrics(), tok)
        // Both runs decode to the same String. Only the last token's identity differs.
        val ordinary = if closed then source else source + Call
        (tok.encode(header) ++ tok.encode(ordinary, parseSpecial = false)).foreach { token =>
          assert(!job.accept(token))
          if !batch then job.deliver()
        }
        assertEquals(events.toList, Nil)
        if closed then assert(!job.accept(tok.specialToken(Call).get))
        job.flush()
        job.finish(FinishReason.Length)
        val result = job.result.join().ok
        val expected = if closed then Seq(ResponseEvent.Calls(Seq(ToolCall("python", ujson.Obj("code" -> source))))) else Seq(ResponseEvent.CallEnd(false))
        assertEquals(result.text, header + source + Call)
        if !closed then assertEquals(Chat.said(encoder.reader(chat), result.text).toolCalls, Nil)
        assertEquals(events.toList, if closed then expected else Nil)
        assertEquals(events.toList ++ live.finish(result), expected)
        for width <- Seq(1, result.text.length) do
          val reader = encoder.reader(chat)
          val early = HarmonySamples.feed(reader, result.sampled, width)
          assertEquals(early ++ reader.finish(result), expected, s"closed=$closed, width=$width")
    }
  }

  test("literal markers in arguments and final text survive every byte split of a delivered call") {
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      val h = Harmony.fromTemplate(None)
      val encoder = PromptEncoder("oss", tok, Some(h), None, None, false, 0)
      val chat = Prompt.Chat(Nil, tools = Seq(lookup))
      val request = CompletionRequest(chat, pastEnd = true)
      val markers = End + Start + "assistant" + Channel + "final" + Body + Call + Return + EndText
      val call = ToolCall("lookup", ujson.Obj("city" -> ("é" + markers)))
      val finalText = "📎 " + markers + " Done."
      val job = Job(request, Encoded(Array.empty, Nil), _ => (), Metrics(), tok)
      val tokens = tok.encode(h.toolSyntax.get.opening(Some("lookup"))) ++ tok.encode(call.argumentsJson, parseSpecial = false) ++
        tok.encode(Call + Start + "assistant" + Channel + "final" + Body) ++ tok.encode(finalText, parseSpecial = false) ++ tok.encode(Return)
      tokens.foreach(job.accept(_))
      job.flush()
      job.finish(FinishReason.Length)
      val result = job.result.join().ok
      val bytes = result.text.getBytes(java.nio.charset.StandardCharsets.UTF_8)
      for at <- 0 to bytes.length do
        val utf8 = Utf8Assembler()
        val reader = encoder.reader(chat)
        val before = utf8.feed(bytes.take(at))
        val after = utf8.feed(bytes.drop(at))
        assertEquals(before + after, result.text)
        val pieces = reader.feed(result.sampled.slice(0, before.length)) ++
          reader.feed(result.sampled.slice(before.length, result.text.length)) ++ reader.finish(result)
        assertEquals(pieces.collect { case ResponseEvent.Calls(cs) => cs }.flatten, Seq(call), s"split $at")
        assertEquals(pieces.collect { case ResponseEvent.Content(s) => s }.mkString, finalText, s"split $at")
        assert(pieces.forall { case ResponseEvent.Calls(_) | ResponseEvent.Content(_) => true; case _ => false })
    }
  }

  test("a demanded opening keeps the tokenizer's ordinary IDs for the entire offered name") {
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      val name = "look json" + Body + "{}" + Call + "suffix"
      val tools = Seq("look", name).map(n => ujson.Obj("name" -> n))
      for (family, h: Harmony) <- formats.collect { case (id, h: Harmony) => id -> h } do
        val encoder = PromptEncoder(family, tok, Some(h), None, None, false, 0)
        val chat = Prompt.Chat(Nil, tools = tools, choice = ToolChoice.Function(name))
        val frame = PromptText.template(End + Start + "assistant") ++ h.toolSyntax.get.openingParts(Some(name)) ++ PromptText.template("{}")
        val sampled = SampledText.opening(frame, tok)
        val said = Chat.said(encoder.reader(chat), CompletionResult(sampled, FinishReason.Stop, 1, 0, 3, 0, 0, stoppedBy = tok.specialToken(Call)))
        assertEquals(said.toolCalls, Seq(ToolCall(name, ujson.Obj())))
    }
  }

  test("a stop-string filter can split or cut a special token across live callbacks") {
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      val h = Harmony.fromTemplate(None)
      val encoder = PromptEncoder("oss", tok, Some(h), None, None, false, 0)
      val chat: Prompt.Chat = Prompt.Chat(Seq(Message(Role.Assistant, "prefilled final")))
      for (suffix, cut) <- Seq("X" -> true, "!" -> false) do
        val r = encoder.reader(chat)
        val pieces = ArrayBuffer.empty[ResponseEvent]
        val req = CompletionRequest(chat, pastEnd = true, stop = Seq("|>X"))
        val job = Job(req, Encoded(Array.empty, Nil), r.sink(pieces += _), Metrics(), tok)
        assert(!job.accept(tok.specialToken(Return).get))
        job.deliver()
        assert(pieces.isEmpty)
        assertEquals(job.accept(tok.encode(suffix).head), cut)
        if !cut then job.flush()
        job.finish(if cut then FinishReason.Stop else FinishReason.Length)
        val result = job.result.join().ok
        val expected = if cut then Seq(ResponseEvent.Content(Return.dropRight(2))) else Nil
        assertEquals(pieces.toSeq ++ r.finish(result), expected)
        assertEquals(encoder.reader(chat).replay(result), expected)
    }
  }

  test("whole and streamed calls need the sampled call stop after automatic, named and required history") {
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      for (family, h: Harmony) <- formats.collect { case (id, h: Harmony) => id -> h } do
        val encoder = PromptEncoder(family, tok, Some(h), None, None, false, 0)
        for choice <- Seq(ToolChoice.Auto, ToolChoice.Required, ToolChoice.Function("lookup"))
            ; prefix <- Seq(Message(Role.Assistant, "Hello"), Message(Role.Assistant, "", reasoning = Some("Wait"))) do
          val user = Seq(Message(Role.User, "Use lookup"))
          val chat = Prompt.Chat(if choice == ToolChoice.Auto then user else user :+ prefix, tools = Seq(lookup), choice = choice)
          val request = CompletionRequest(chat)
          val named = h.toolSyntax.get.opening(Some("lookup"))
          val prompt = tok.decode(encoder.encode(chat).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))))
          if choice != ToolChoice.Auto then assert(prompt.endsWith(End + Start + "assistant" + h.reasoningMarkers.open), prompt)
          val payload = """{"city":"Bern"}"""
          val text = (if choice == ToolChoice.Auto then "" else "Check." + End + Start + "assistant") + named + payload
          for (reason, stop, completed) <- Seq(
              (FinishReason.Stop, Some(tok.specialToken(Call).get), true),
              (FinishReason.Stop, Some(tok.specialToken(Return).get), false),
              (FinishReason.Stop, None, false), (FinishReason.Length, None, false), (FinishReason.Context, None, false)) do
            val sampled = SampledText.opening(PromptText.template(text), tok)
            val result = CompletionResult(sampled, reason, 1, 0, 3, 0, 0, stoppedBy = stop)
            val whole = ChatEvents.answered(request, result, encoder.reader)
            val deltas = ArrayBuffer.empty[ujson.Obj]
            val stream = StreamDeltas.output(request, encoder.reader, (d, _) => deltas += d)
            (0 until text.length by 2).foreach(at => stream.feed(sampled.slice(at, (at + 2).min(text.length))))
            val finish = stream.finish(reason, stop)
            val missing = choice != ToolChoice.Auto && reason == FinishReason.Stop && !completed
            assertEquals(stream.lacksCall(reason), missing)
            assertEquals(whole.isLeft, missing)
            assertEquals(finish, if completed then "tool_calls" else reason.tag)
            val calls = deltas.flatMap(_.obj.get("tool_calls").toList.flatMap(_.arr))
            assertEquals(calls.size, if completed then 1 else 0)
            whole.foreach { answer =>
              assertEquals(answer("finish_reason").str, finish)
              assertEquals(answer("message").obj.contains("tool_calls"), completed)
              if completed then
                val function = answer("message")("tool_calls")(0)("function")
                assertEquals(function, calls.head("function"))
                assertEquals(function("name").str, "lookup")
                assertEquals(function("arguments").str, payload)
            }
    }
  }

  test("a stop sampled by the plain or standalone-draft scheduler completes the same HTTP call") {
    import MadeUpGguf.Meta.*
    import SlidingWindowFixture.{context, modelFile, tokens, vocab}
    modelFile(19, everywhere = true) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = context)
      // Give two consecutive greedy tokens the spellings of an arguments object and the
      // call stop. Only their spellings change. The scheduler samples real target logits.
      val (input, body, stop) = (0 until vocab).iterator.map { seed =>
        val input = Input.tokens(tokens(4, seed))
        val session = model.newSession(context)
        val first = Top.of(session.eval(input), 1).indices(0)
        val second = Top.of(session.eval(Array(Input.token(first))), 1).indices(0)
        (input, first, second)
      }.find((_, first, second) => first != second).get
      val h = Harmony.fromTemplate(None)
      val header = h.toolSyntax.get.opening(Some("lookup"))
      for choice <- Seq(ToolChoice.Auto, ToolChoice.Function("lookup")) do
        val text = (if choice == ToolChoice.Auto then header else "") + "{}"
        val markers = Seq(Start, End, Channel, Body, Constrain)
        val alphabet = (33 to 126).map(_.toChar.toString) :+ "Ġ"
        val words = Vector.tabulate(vocab)(i => if i == body then text.replace(' ', 'Ġ') else if i == stop then Call else s"t$i") ++ markers ++ alphabet
        val kinds = Vector.tabulate(vocab)(i => if i == stop then 3 else 1) ++ markers.map(_ => 3) ++ alphabet.map(_ => 1)
        val meta = Seq("tokenizer.ggml.model" -> Str("gpt2"), "tokenizer.ggml.tokens" -> Strings(words),
          "tokenizer.ggml.token_type" -> Ints(kinds), "tokenizer.ggml.eos_token_id" -> Num(stop))
        MadeUpGguf.withFile(meta, Nil) { vocabulary =>
          val tok = Tokenizer.fromGguf(vocabulary)
          val encoder = PromptEncoder("tiny", tok, Some(h), None, None, false, 0)
          val chat = Prompt.Chat(Seq(Message(Role.User, "Look it up")), tools = Seq(lookup), choice = choice)
          // The scheduler starts at the arguments. Supply the earlier sampled frame to both readers.
          val prefix = SampledText.opening(PromptText.template(if choice == ToolChoice.Auto then "" else End + Start + "assistant" + header), tok)
          for speculative <- Seq(false, true); budget <- Seq(1, 2); pastEnd <- Seq(false, true) do
            val request = CompletionRequest(chat, SamplingParams.Greedy, budget, pastEnd = pastEnd)
            val deltas = ArrayBuffer.empty[ujson.Obj]
            val stream = StreamDeltas.output(request, encoder.reader, (d, _) => deltas += d)
            stream.feed(prefix)
            val metrics = Metrics()
            val job = Job(request, Encoded(input, Nil), stream.feed, metrics, tok)
            val commands = new LinkedBlockingQueue[Command]
            commands.put(Command.Generate(job))
            job.result.whenComplete((_, _) => commands.put(Command.Shutdown)): Unit
            val options = EngineOptions(contextSize = context, parallel = 1, draftLength = 2, draftMinConfidence = 0)
            val draft = Option.when(speculative)(Transformer(CpuBackend(), file, maxBatch = context).newSession(context))
            Scheduler(model, draft, None, None, None, options, false, metrics, encoder.stopTokens, commands).run()
            val result = job.result.join().ok
            assertEquals(result.draftedTokens > 0, speculative)
            val delivered = pastEnd && budget == 2
            assertEquals((result.text, result.completionTokens), if delivered then (text + Call, 2) else (text, 1))
            assertEquals(result.stoppedBy, Option.when(!pastEnd && budget == 2)(stop))
            val transcript = result.copy(sampled = SampledText(prefix.text + result.text,
              prefix.specials ++ result.specials.map(_.relativeTo(-prefix.text.length))))
            val pieces = encoder.reader(chat).replay(transcript)
            // The synthetic automatic header was one ordinary token. Only the named
            // request received the sampled header before the arguments.
            val named = choice == ToolChoice.Function("lookup")
            val completed = named && budget == 2
            val expectedPieces = if completed then Seq(ResponseEvent.Calls(Seq(ToolCall("lookup", ujson.Obj()))))
              else if named then Seq(ResponseEvent.CallEnd(false)) else Nil
            assertEquals(pieces, expectedPieces)
            val whole = ChatEvents.answered(request, transcript, encoder.reader).toOption.get
            val expected = if completed then "tool_calls" else result.finish.tag
            assertEquals(whole("finish_reason").str, expected)
            assertEquals(stream.finish(result), expected)
            assertEquals(deltas.exists(_.obj.contains("tool_calls")), completed)
            assertEquals(whole("message").obj.contains("tool_calls"), completed)
        }
    }
  }

  test("a delivered call stop releases the call and the following final channel during streaming") {
    with20b { file =>
      val h = Harmony.fromTemplate(None)
      val tok = Tokenizer.fromGguf(file)
      val encoder = PromptEncoder("oss", tok, Some(h), None, None, false, 0)
      for name <- Seq("lookup", "python") do
        val native = name == "python"
        val chat = Prompt.Chat(Nil, tools = Seq(ujson.Obj("name" -> name)))
        val req = CompletionRequest(chat, pastEnd = true)
        val body = if native then "print(4)" else "{}"
        val wire = h.toolSyntax.get.opening(Some(name)) + body + Call + Start + "assistant" + Channel + "final" + Body + "Done."
        val deltas = ArrayBuffer.empty[ujson.Obj]
        val stream = StreamDeltas.output(req, encoder.reader, (d, _) => deltas += d)
        val job = Job(req, Encoded(Array.empty, Nil), stream.feed, Metrics(), tok)
        tok.encode(wire).foreach { id =>
          assert(!job.accept(id))
          job.deliver()
        }
        job.finish(FinishReason.Length)
        val result = job.result.join().ok
        val call = ToolCall(name, if native then ujson.Obj("code" -> body) else ujson.Obj())
        val publicReader = encoder.reader(chat)
        val publicPieces = publicReader.replay(result)
        assertEquals(publicPieces, Seq(ResponseEvent.Calls(Seq(call)), ResponseEvent.Content("Done.")))
        val expected = Message(Role.Assistant, "Done.", Seq(call))
        assertEquals(Chat.said(encoder.reader(chat), result), expected)
        assertEquals(Chat.said(encoder.reader(chat), wire).toolCalls, Nil)
        assertEquals(deltas.flatMap(_.obj.get("content")).map(_.str).mkString, "Done.")
        assertEquals(stream.finish(FinishReason.Length), "tool_calls")
        val calls = deltas.flatMap(_.obj.get("tool_calls")).flatMap(_.arr).map(_("function"))
        assertEquals(calls.toList, List(ujson.Obj("name" -> name, "arguments" -> (if native then """{"code":"print(4)"}""" else "{}"))))
    }
  }

  test("each other format keeps main's HTTP finish reasons on both sides of the call terminator") {
    // The baseline's formats, and Gemma 2's, which was recorded later into a file of its own.
    val recorded = Seq("main", scallama.tokenizer.PromptParityCases.Later).flatMap { file =>
      Using.resource(Source.fromResource(s"prompt-parity/$file-finishes.tsv")) { src =>
        src.getLines().map(_.split("\t", -1)).collect { case Array(f, key, events) => (f, key) -> events }.toVector
      }
    }.toMap
    val req = CompletionRequest(Prompt.Chat(Nil, tools = Seq(lookup)))
    for (family, format) <- formats if !family.startsWith("harmony")
        ; (cut, text) <- FinishParity.cuts(format); reason <- FinishReason.values do
      val reader = (p: Prompt.Chat) => ResponseReader(format, false, p.tools)
      val main = recorded(family -> (cut + "/stream"))
      val valid = (main.contains("Calls(") || main.contains("CallStart(")) && !main.contains("CallEnd(false)")
      val expected = if valid then "tool_calls" else reason.tag
      val stream = StreamDeltas.output(req, reader, (_, _) => ())
      text.grouped(3).foreach(s => stream.feed(SampledText(s)))
      assertEquals(stream.finish(reason), expected, s"$family/$cut/stream")
      val whole = ChatEvents.answered(req, CompletionResult(text, reason, 1, 0, 1, 0, 0), reader).toOption.get
      assertEquals(whole("finish_reason").str, expected, s"$family/$cut/whole")
  }
