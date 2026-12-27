package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, Fixtures, PromptEncoder, RequestConstraints, StrictToolFormat}
import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{ChatTemplate, MistralForms, PromptText, SampledText}

class MistralFormatsFlowSuite extends munit.FunSuite:
  import Fixtures.ok
  import MistralNamedSuite.tokenizer

  private val user = ujson.Obj("role" -> "user", "content" -> "Look up both cities.")
  private val bern = """{"city":"Bern"}"""
  private val rome = """{"city":"Rome"}"""
  private val native = List("a7Y3m42Tq", "X51hK6D8p")
  private val external = List("call_2f8c1b7245ef431ab9d467ce", "call_2f8c1b72d3c04671b9d467ce")
  private val result = """\[TOOL_RESULTS\]([A-Za-z0-9]{9})\[TOOL_CONTENT\](.*?)\[/TOOL_RESULTS\]""".r

  private def tool(name: String) =
    val city = ujson.Obj("type" -> "string", "enum" -> ujson.Arr("Bern"))
    val schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> city),
      "required" -> ujson.Arr("city"), "additionalProperties" -> false)
    ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "strict" -> true, "parameters" -> schema))

  private def history(ids: List[String]) =
    def call(id: String, args: String) = ujson.Obj("type" -> "function", "id" -> id,
      "function" -> ujson.Obj("name" -> "weather", "arguments" -> args))
    def reply(id: String, text: String) = ujson.Obj("role" -> "tool", "tool_call_id" -> id, "content" -> text)
    val turn = ujson.Obj("role" -> "assistant", "tool_calls" -> ujson.Arr(call(ids.head, bern), call(ids.last, rome)))
    ujson.Arr(user, turn, reply(ids.last, "Sunny"), reply(ids.head, "Snow"))

  for (label, source) <- Seq("Small 3.2" -> MistralForms.id, "Small 2501" -> MistralForms.list) do
    val list = source == MistralForms.list
    val template = ChatTemplate.select("mistral3", tokenizer.specialToken(_).isDefined, Some(source)).get
    val encoder = PromptEncoder("mistral3", tokenizer, Some(template), None, None, false, 0)
    val format = StrictToolFormat.from(template)
    val parser = RequestParser("mistral3", encoder.supportsTools, false, false,
      toolFormat = format, reasonsBeforeCall = encoder.reasonsBeforeCall)

    def prompt(request: CompletionRequest) =
      val inputs = encoder.encode(request.prompt, request.automaticNativeTools, request.jsonAnswer).ok.inputs
      tokenizer.decode(inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))))

    def payload(id: String, args: String) =
      if list then s"""{"name": "weather", "arguments": $args, "id": "$id"}"""
      else s"weather[CALL_ID]${id}[ARGS]$args"

    test(s"$label binds the named strict tool and its argument schema through the complete call") {
      val choice = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather"))
      val body = ujson.Obj("messages" -> ujson.Arr(user), "tools" -> ujson.Arr(tool("forecast"), tool("weather")),
        "tool_choice" -> choice, "think" -> false, "stream" -> true)
      val parsed = parser.parse(body, chat = true).ok
      val request = parsed.request
      assertEquals(request.autoTools.keySet, Set("weather"))
      assert(!request.parallelToolCalls && !request.bareJson)
      val text = prompt(request)
      val header = if list then """[{"name": "weather", "arguments": """ else "weather[CALL_ID]000000000[ARGS]"
      assert(text.endsWith("[/INST][TOOL_CALLS]" + header), text)
      val inner = payload(if list then native.head else "000000000", bern)
      val parts = PromptText.template((if list then s"[$inner]" else inner).stripPrefix(header))
      val ids = tokenizer.encode(parts)
      val vocab = GrammarVocabulary(tokenizer, encoder.stopTokens)
      val constraints = RequestConstraints(encoder, Some(template), format, vocab)
      val held = encoder.afterReasoning(request, constraints.sampler(request).ok, vocab).get
      val greedy = Sampler(SamplingParams.Greedy)
      // The name is prefilled. Prefer a city outside the enum at its first letter.
      def token(s: String) = tokenizer.encode(s).head
      val preferred = Map(token("B") -> token("R"))
      def write(id: Int): Unit =
        assert(!held.closed, parts.text)
        val scores = Array.fill(tokenizer.vocabSize)(0f)
        scores(id) = 1f
        preferred.get(id).foreach(other => scores(other) = 2f)
        assertEquals(held.sample(scores, greedy), id, parts.text)
      ids.foreach(write)
      if !held.closed then write(tokenizer.eos)
      val answer = CompletionResult(SampledText.opening(parts, tokenizer), FinishReason.Stop, 1, 0, ids.length, 0, 0)
      val whole = ChatEvents.answered(request, answer, encoder.reader).ok
      assertEquals(whole("finish_reason").str, "tool_calls")
      assertEquals(whole("message")("tool_calls").arr.map(_("function")).toList,
        List[ujson.Value](ujson.Obj("name" -> "weather", "arguments" -> bern)))
      val sent = Vector.newBuilder[ujson.Value]
      val events = new AnswerStream.Events:
        def apply(data: String): Unit = if data != "[DONE]" then sent += ujson.read(data)
      ChatEvents.streamEvents(parsed, ChatEvents.Reply("mistral3", chat = true), encoder.reader, events) { feed =>
        answer.text.indices.foreach(at => feed(answer.sampled.slice(at, at + 1)))
        Right(answer)
      }
      val choices = sent.result().map(_("choices")(0))
      assertEquals(choices.last("finish_reason").str, "tool_calls")
      val functions = choices.flatMap(_("delta").obj.get("tool_calls")).flatMap(_.arr).map(_("function"))
      assertEquals(functions.flatMap(_.obj.get("name")).map(_.str), Vector("weather"))
      assertEquals(functions.map(_("arguments").str).mkString, bern)
    }

    test(s"$label pairs reversed tool results with their calls, including client IDs that need mapping") {
      for ids <- Seq(native, external) do
        val request = parser.parse(ujson.Obj("messages" -> history(ids)), chat = true).ok.request
        val text = prompt(request)
        val results = result.findAllMatchIn(text).toList
        assertEquals(results.map(_.group(2)), List("Snow", "Sunny"), text)
        val mapped = results.map(_.group(1))
        assertEquals(mapped.distinct.size, 2, text)
        if ids == native then assertEquals(mapped, ids)
        val first = payload(mapped.head, bern)
        val second = payload(mapped.last, rome)
        val calls = if list then s"[$first, $second]" else first + "[TOOL_CALLS]" + second
        assert(text.contains("[TOOL_CALLS]" + calls + "</s>[TOOL_RESULTS]"), text)
        assertEquals(prompt(request), text)
    }

    test(s"$label changing only a result ID does not hide a repeated call") {
      val turns = ujson.Arr.from(history(native).arr ++ history(external).arr.drop(1))
      val request = parser.parse(ujson.Obj("messages" -> turns), chat = true).ok.request
      request.prompt match
        case chat: scallama.Prompt.Chat => assertEquals(IdenticalCall.looping(chat).size, 2)
        case _ => fail("expected a chat")
    }
