package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Prompt, Rejection}
import scallama.tokenizer.{ChatTemplate, Message, ResponseReader, Role, SampledText, ToolCall, ToolChoice}
import scala.collection.mutable.ArrayBuffer

/** The whole-answer path decides from the calls in the finished choice, not from raw text. */
class IdenticalCallServerSuite extends munit.FunSuite:
  private val name = "get_weather"
  private val offered: Seq[ujson.Value] = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name)))
  // The call twice in a row: the next identical one would be the third.
  private def history(args: ujson.Value) = Seq(
    Message(Role.User, "Weather in Paris?"),
    Message(Role.Assistant, "", Seq(ToolCall(name, args))),
    Message(Role.Tool, "sunny"),
    Message(Role.Assistant, "", Seq(ToolCall(name, args))),
    Message(Role.Tool, "sunny"),
  )
  private def request(messages: Seq[Message], choice: ToolChoice = ToolChoice.Auto) =
    CompletionRequest(Prompt.Chat(messages, tools = offered, choice = choice))
  private def reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Llama3, chat.thinking, chat.tools)
  private def completed(text: String) = CompletionResult(text, FinishReason.Stop, 9, 0, 4, 1, 2)
  private def llama(args: String) = s"""{"name": "$name", "parameters": $args}"""
  private def recover(req: CompletionRequest, text: String, again: CompletionRequest => Either[Rejection, CompletionResult]) =
    OpenAiServer.recovered(req, completed(text), reader, again)
  private def parsed(req: CompletionRequest) = Parsed(req, stream = true, includeUsage = true)
  private def reply = OpenAiServer.Reply("test", chat = true)

  private class Events:
    val data = ArrayBuffer.empty[String]
    def events = data.filter(_ != "[DONE]").map(ujson.read(_))
    def choices = events.flatMap(_("choices").arr)
    def calls = choices.flatMap(_("delta").obj.get("tool_calls").toSeq.flatMap(_.arr))
    def starts = calls.filter(_.obj.contains("id"))
    def arguments(index: Int) = calls.filter(c => c("index").num.toInt == index && !c.obj.contains("id")).map(_("function")("arguments").str).mkString
    def content = choices.flatMap(_("delta").obj.get("content")).map(_.str).mkString
    def args = calls.map(_("function")("arguments").str).mkString
    def finish = choices.last("finish_reason").str
    def lastUsage = events.last("usage")

    /** Call IDs are fresh at random; compare the rest of the deltas. */
    def withoutIds = events.map { json =>
      json("choices").arr.foreach { choice =>
        choice.obj.get("delta").flatMap(_.obj.get("tool_calls")).foreach(_.arr.foreach { call =>
          if call.obj.contains("id") then call("id") = "call_id"
        })
      }
      json
    }

  test("a whole answer that only repeats an answered call is generated again without tools") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val attempts = ArrayBuffer.empty[CompletionRequest]
    val retry = completed("It is sunny in Paris.")
    val out = recover(req, llama("""{ "city" : "Paris" }"""), asked => { attempts += asked; Right(retry) })
    val (asked, generated) = out.toOption.get
    assertEquals(asked, IdenticalCall.withoutTools(req))
    assertEquals(generated, retry)
    assertEquals(attempts.toSeq, Seq(asked))
  }

  test("a call repeated once, as an agent checks again, is an answer and does not retry") {
    val req = request(history(ujson.Obj("city" -> "Paris")).take(3))
    val out = recover(req, llama("""{"city": "Paris"}"""), _ => fail("retried"))
    assertEquals(out, Right((req, completed(llama("""{"city": "Paris"}""")))))
  }

  test("the same tool with another city is an answer and does not retry") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val attempts = ArrayBuffer.empty[CompletionRequest]
    val original = completed(llama("""{"city":"Lyon"}"""))
    assertEquals(recover(req, original.text, asked => { attempts += asked; Right(completed("unused")) }), Right((req, original)))
    assert(attempts.isEmpty)
  }

  test("a call in the first turn has nothing to repeat") {
    val req = request(Seq(Message(Role.User, "Weather in Paris?")))
    val attempts = ArrayBuffer.empty[CompletionRequest]
    val original = completed(llama("""{"city":"Paris"}"""))
    assertEquals(recover(req, original.text, asked => { attempts += asked; Right(completed("unused")) }), Right((req, original)))
    assert(attempts.isEmpty)
  }

  test("an answer in words does not retry") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val attempts = ArrayBuffer.empty[CompletionRequest]
    val original = completed("It is sunny in Paris.")
    assertEquals(recover(req, original.text, asked => { attempts += asked; Right(completed("unused")) }), Right((req, original)))
    assert(attempts.isEmpty)
  }

  test("a repeated call under a required choice does not retry") {
    val req = request(history(ujson.Obj("city" -> "Paris")), ToolChoice.Required)
    val attempts = ArrayBuffer.empty[CompletionRequest]
    val original = completed(llama("""{"city":"Paris"}"""))
    assertEquals(recover(req, original.text, asked => { attempts += asked; Right(completed("unused")) }), Right((req, original)))
    assert(attempts.isEmpty)
  }

  test("one new call among repeats is an answer and does not retry") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val attempts = ArrayBuffer.empty[CompletionRequest]
    val original = completed(llama("""{"city":"Paris"}""") + "; " + llama("""{"city":"Lyon"}"""))
    assertEquals(recover(req, original.text, asked => { attempts += asked; Right(completed("unused")) }), Right((req, original)))
    assert(attempts.isEmpty)
  }

  test("a retry that writes the call again returns the repeated call, not the call as text") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val first = llama("""{"city":"Paris"}""")
    assertEquals(recover(req, first, _ => Right(completed(first))), Right((req, completed(first))))
  }

  test("a streamed retry that writes the call again sends the held call") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val captured = Events()
    val again = completed(llama("""{"city":"Paris"}"""))
    OpenAiServer.streamEvents(parsed(req), reply, reader, event => captured.data += event, Some { sink =>
      sink(again.sampled)
      Right(again)
    }) { feed =>
      feed(SampledText(llama("""{"city":"Paris"}""")))
      Right(completed("first"))
    }
    assertEquals(captured.content, "")
    assertEquals(captured.starts.map(_("function")("name").str).toSeq, Seq(name))
    assertEquals(ujson.read(captured.arguments(0)), ujson.Obj("city" -> "Paris"))
    assertEquals(captured.finish, "tool_calls")
    assertEquals(captured.data.last, "[DONE]")
  }

  test("a rejection of the retry is a refusal") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val rejection = Rejection.InvalidInput("the retry failed")
    assertEquals(recover(req, llama("""{"city":"Paris"}"""), _ => Left(rejection)), Left(rejection))
  }

  test("a streamed repeat is held, dropped and regenerated without tools") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val seen = ArrayBuffer.empty[Prompt.Chat]
    val tracking: Prompt.Chat => ResponseReader = { chat => seen += chat; reader(chat) }
    val captured = Events()
    val retries = ArrayBuffer.empty[String]
    val retried = CompletionResult("It is sunny in Paris.", FinishReason.Stop, 11, 0, 5, 1, 2)
    OpenAiServer.streamEvents(parsed(req), reply, tracking, event => captured.data += event, Some { sink =>
      retries += "again"
      sink(retried.sampled)
      Right(retried)
    }) { feed =>
      feed(SampledText(llama("""{"city":"Paris"}""")))
      Right(completed("first"))
    }
    assertEquals(retries.toSeq, Seq("again"))
    // The first attempt, the retry, and the retry read once more with the tools.
    assertEquals(seen.size, 3)
    assert(seen.head.tools.nonEmpty)
    assertEquals(seen(1).tools, Nil)
    assert(captured.calls.isEmpty)
    assertEquals(captured.content, retried.text)
    assertEquals(captured.finish, "stop")
    assertEquals(captured.data.last, "[DONE]")
    assertEquals(captured.lastUsage("completion_tokens").num, 5.0)
  }

  test("a streamed call with new arguments is sent and no retry runs") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val captured = Events()
    val retries = ArrayBuffer.empty[String]
    OpenAiServer.streamEvents(parsed(req), reply, reader, event => captured.data += event, Some { sink =>
      retries += "again"
      sink(SampledText("unused"))
      Right(completed("unused"))
    }) { feed =>
      feed(SampledText(llama("""{"city":"Lyon"}""")))
      Right(completed("first"))
    }
    assert(retries.isEmpty)
    assertEquals(captured.starts.size, 1)
    val first = captured.starts.head
    assertEquals(first("index").num, 0.0)
    assert(first("id").str.startsWith("call_"))
    assertEquals(first("function")("name").str, name)
    assert(captured.calls.forall(_("index").num == 0.0))
    assertEquals(ujson.read(captured.arguments(0)), ujson.Obj("city" -> "Lyon"): ujson.Value)
    assertEquals(captured.finish, "tool_calls")
    assertEquals(captured.data.last, "[DONE]")
  }

  test("two held new calls keep their own indexes when released") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val captured = Events()
    val retries = ArrayBuffer.empty[String]
    OpenAiServer.streamEvents(parsed(req), reply, reader, event => captured.data += event, Some { sink =>
      retries += "again"
      sink(SampledText("unused"))
      Right(completed("unused"))
    }) { feed =>
      feed(SampledText(llama("""{"city":"Lyon"}""") + "; " + llama("""{"city":"Rome"}""")))
      Right(completed("first"))
    }
    assert(retries.isEmpty)
    assertEquals(captured.starts.map(_("index").num.toInt).toList, List(0, 1))
    assertEquals(captured.starts.map(_("id").str).distinct.size, 2)
    assertEquals(captured.starts.map(_("function")("name").str).toList, List(name, name))
    assertEquals(ujson.read(captured.arguments(0)), ujson.Obj("city" -> "Lyon"): ujson.Value)
    assertEquals(ujson.read(captured.arguments(1)), ujson.Obj("city" -> "Rome"): ujson.Value)
    assert(captured.calls.forall(c => c("index").num == 0.0 || c("index").num == 1.0))
    assertEquals(captured.finish, "tool_calls")
    assertEquals(captured.data.last, "[DONE]")
  }

  test("a held call that is new streams the same deltas as an unguarded call") {
    val unguarded = request(Seq(Message(Role.User, "Weather in Paris?")))
    val guarded = request(history(ujson.Obj("city" -> "Berlin")))
    val plain = Events()
    val held = Events()
    val same = reply
    def run(req: CompletionRequest, captured: Events, again: Option[(SampledText => Unit) => Either[Rejection, CompletionResult]]): Unit =
      OpenAiServer.streamEvents(parsed(req), same, reader, event => captured.data += event, again) { feed =>
        feed(SampledText(llama("""{"city":"Paris"}""")))
        Right(completed("first"))
      }
    run(unguarded, plain, None)
    run(guarded, held, Some(_ => fail("a new call is not a repeat")))
    assertEquals(held.withoutIds, plain.withoutIds)
    assertEquals(held.calls.map(_("index").num), plain.calls.map(_("index").num))
    assertEquals(plain.data.last, "[DONE]")
    assertEquals(held.data.last, "[DONE]")
  }

  test("a word answer with a guard active streams the words without retrying") {
    val req = request(history(ujson.Obj("city" -> "Paris")))
    val captured = Events()
    val retries = ArrayBuffer.empty[String]
    OpenAiServer.streamEvents(parsed(req), reply, reader, event => captured.data += event, Some { sink =>
      retries += "again"
      sink(SampledText("unused"))
      Right(completed("unused"))
    }) { feed =>
      feed(SampledText("It is sunny in Paris."))
      Right(completed("first"))
    }
    assert(retries.isEmpty)
    assertEquals(captured.content, "It is sunny in Paris.")
    assert(captured.calls.isEmpty)
    assertEquals(captured.finish, "stop")
    assertEquals(captured.data.last, "[DONE]")
  }

  test("with no guard the stream is byte-identical whether or not a retry is offered") {
    val req = request(Seq(Message(Role.User, "Weather in Paris?")))
    val one = Events()
    val two = Events()
    val same = reply
    def run(captured: Events, again: Option[(SampledText => Unit) => Either[Rejection, CompletionResult]]): Unit =
      OpenAiServer.streamEvents(parsed(req), same, reader, event => captured.data += event, again) { feed =>
        feed(SampledText(llama("""{"city":"Paris"}""")))
        Right(completed("first"))
      }
    run(one, None)
    run(two, Some(_ => fail("a first turn has no guard to retry")))
    def ids(event: String) = event.replaceAll("call_[0-9a-f]{24}", "call_X")
    assertEquals(two.data.toSeq.map(ids), one.data.toSeq.map(ids))
    assert(one.calls.nonEmpty)
  }

  test("a call rejected at its envelope depth cannot trigger a whole or streamed retry") {
    val args = """{"city":[]}"""
    val req = request(history(ujson.read(args)))
    val raw = llama(args)
    scallama.Preparation.during(scallama.ServingLimits.resolve().copy(jsonDepth = 2), 0) {
      assertEquals(recover(req, raw, _ => fail("retried an invalid envelope")), Right(req -> completed(raw)))
      val stream = OpenAiServer.StreamOutput(req, reader, (_, _) => ())
      raw.grouped(3).foreach(chunk => stream.feed(SampledText(chunk)))
      assertEquals(stream.finish(completed(raw)), "stop")
      assert(!stream.repeated)
      assert(!IdenticalCall.isRepeat(IdenticalCall.Guard(history(ujson.read("""{"city":[[]]}""")).flatMap(_.toolCalls), offered), name, """{"city":[[]]}"""))
    }
  }
