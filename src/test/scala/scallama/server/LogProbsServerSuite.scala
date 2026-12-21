package scallama.server

import scallama.{Alternative, CompletionRequest, CompletionResult, FinishReason, Prompt, StrictToolFormat, TokenLogProb}
import scallama.tokenizer.{ChatTemplate, Message, ResponseReader, Role, SampledText, ToolCall}
import scala.collection.mutable.ArrayBuffer

class LogProbsServerSuite extends munit.FunSuite:
  private def parse(body: ujson.Obj, chat: Boolean = true, supportsTools: Boolean = false, toolFormat: StrictToolFormat = StrictToolFormat.Unsupported): Either[Refusal, Parsed] =
    RequestParser("test", supportsTools, false, false, toolFormat = toolFormat).parse(body.render().getBytes(java.nio.charset.StandardCharsets.UTF_8), chat)

  private def chatBody(fields: (String, ujson.Value)*): ujson.Obj =
    ujson.Obj.from(Seq("model" -> ujson.Str("test"), "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi"))) ++ fields)

  private def reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)

  private def completionBody(fields: (String, ujson.Value)*): ujson.Obj =
    ujson.Obj.from(Seq("model" -> ujson.Str("test"), "prompt" -> ujson.Str("hi")) ++ fields)

  test("parser reads chat logprobs") {
    val withTop = parse(chatBody("logprobs" -> true, "top_logprobs" -> 3))
    assertEquals(withTop.toOption.get.request.logProbs, Some(3))
    val alone = parse(chatBody("logprobs" -> true))
    assertEquals(alone.toOption.get.request.logProbs, Some(0))
  }

  test("parser refuses invalid chat logprobs") {
    val noFlag = parse(chatBody("top_logprobs" -> 2))
    assert(noFlag.isLeft)
    val tooHigh = parse(chatBody("logprobs" -> true, "top_logprobs" -> 21))
    assert(tooHigh.isLeft)
    val schema = parse(chatBody(
      "logprobs" -> true,
      "response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "r", "schema" -> ujson.Obj("type" -> "object"))),
    ), toolFormat = StrictToolFormat.LlamaJson)
    assert(schema.isLeft)
  }

  test("parser refuses completions logprobs integer") {
    val refused = parse(completionBody("logprobs" -> 5), chat = false)
    assert(refused.isLeft)
    assert(refused.left.toOption.get.message.contains("/v1/chat/completions"))
  }

  private def sampleEntries: Seq[TokenLogProb] =
    Seq(
      TokenLogProb(1, "Hel", Array[Byte](72, 101, 108), -0.12, Seq(Alternative(2, "He", Array[Byte](72, 101), -1.5))),
      TokenLogProb(3, "lo", Array[Byte](108, 111), -0.5, Nil),
    )

  test("answerChoice includes logprobs when requested") {
    val request = CompletionRequest(Prompt.Chat(Nil), logProbs = Some(1))
    val result = CompletionResult("Hello", FinishReason.Stop, 1, 0, 2, 0, 0, logProbs = sampleEntries)
    val choice = OpenAiServer.answerChoice(request, result, reader)
    val content = choice("logprobs")("content").arr
    assertEquals(content.length, 2)
    assertEquals(content(0)("token").str, "Hel")
    assertEquals(content(0)("logprob").num, -0.12)
    assertEquals(content(0)("bytes").arr.map(_.num.toInt).toList, List(72, 101, 108))
    assertEquals(content(0)("top_logprobs").arr.length, 1)
    assertEquals(content(0)("top_logprobs")(0)("token").str, "He")
    assertEquals(content(1)("top_logprobs").arr.length, 0)

    val off = CompletionRequest(Prompt.Chat(Nil))
    val noLp = OpenAiServer.answerChoice(off, result.copy(logProbs = Nil), reader)
    assert(!noLp.obj.contains("logprobs"))
  }

  test("streamEvents drains logprobs into chunks without loss or repetition") {
    val request = CompletionRequest(Prompt.Chat(Nil), logProbs = Some(1))
    val parsed = Parsed(request, stream = true, includeUsage = false)
    val reply = OpenAiServer.Reply("test", chat = true)
    val events = ArrayBuffer.empty[String]
    val made = ArrayBuffer.empty[TokenLogProb]
    val drain = () => { val now = made.toSeq; made.clear(); now }
    val entries = sampleEntries
    OpenAiServer.streamEvents(parsed, reply, reader, events += _, again = None, logProbs = drain) { feed =>
      made += entries(0)
      feed(SampledText("Hel"))
      made += entries(1)
      feed(SampledText("lo"))
      Right(CompletionResult("Hello", FinishReason.Stop, 1, 0, 2, 0, 0, logProbs = entries))
    }
    val chunks = events.filter(_ != "[DONE]").map(ujson.read(_))
    val logprobs = chunks.flatMap(_("choices")(0).obj.get("logprobs")).flatMap(_("content").arr)
    assertEquals(logprobs.map(_("token").str).toList, List("Hel", "lo"))
    val withLp = chunks.filter(_("choices")(0).obj.contains("logprobs"))
    assert(withLp.nonEmpty)

    val plainEvents = ArrayBuffer.empty[String]
    val plainReq = Parsed(CompletionRequest(Prompt.Chat(Nil)), stream = true, includeUsage = false)
    OpenAiServer.streamEvents(plainReq, reply, reader, plainEvents += _) { feed =>
      feed(SampledText("Hello"))
      Right(CompletionResult("Hello", FinishReason.Stop, 1, 0, 2, 0, 0))
    }
    val plainChunks = plainEvents.filter(_ != "[DONE]").map(ujson.read(_))
    assert(plainChunks.forall(!_("choices")(0).obj.contains("logprobs")))
  }

  test("stale logprobs are cleared before an identical-call retry") {
    val name = "get_weather"
    val offered = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name)))
    val history = Seq(
      Message(Role.User, "Weather in Paris?"),
      // The call twice in a row: the third identical one is retried.
      Message(Role.Assistant, "", Seq(ToolCall(name, ujson.Obj("city" -> "Paris")))),
      Message(Role.Tool, "sunny"),
      Message(Role.Assistant, "", Seq(ToolCall(name, ujson.Obj("city" -> "Paris")))),
      Message(Role.Tool, "sunny"),
    )
    val request = CompletionRequest(Prompt.Chat(history, tools = offered), logProbs = Some(1))
    val parsed = Parsed(request, stream = true, includeUsage = false)
    val reply = OpenAiServer.Reply("test", chat = true)
    val llamaReader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Llama3, chat.thinking, chat.tools)
    val events = ArrayBuffer.empty[String]
    val made = ArrayBuffer.empty[TokenLogProb]
    val drain = () => { val now = made.toSeq; made.clear(); now }
    val stale = Seq(TokenLogProb(10, "stale", Array[Byte](115, 116, 97, 108, 101), -0.9, Nil))
    val retryLp = Seq(
      TokenLogProb(20, "It", Array[Byte](73, 116), -0.2, Nil),
      TokenLogProb(21, " is", Array[Byte](32, 105, 115), -0.3, Nil),
    )
    val llamaCall = """{"name": "get_weather", "parameters": {"city": "Paris"}}"""
    OpenAiServer.streamEvents(parsed, reply, llamaReader, events += _, Some { sink =>
      made ++= retryLp
      sink(SampledText("It is"))
      Right(CompletionResult("It is", FinishReason.Stop, 1, 0, 2, 0, 0, logProbs = retryLp))
    }, logProbs = drain) { feed =>
      made ++= stale
      feed(SampledText(llamaCall))
      Right(CompletionResult(llamaCall, FinishReason.Stop, 1, 0, 2, 0, 0, logProbs = stale))
    }
    val chunks = events.filter(_ != "[DONE]").map(ujson.read(_))
    val logprobs = chunks.flatMap(_("choices")(0).obj.get("logprobs")).flatMap(_("content").arr)
    assertEquals(logprobs.map(_("token").str).toList, List("It", " is"))
    assert(logprobs.forall(_("token").str != "stale"))
  }
