package scallama.server

import scallama.{CompletionResult, FinishReason, Fixtures, PromptEncoder, RequestConstraints, StrictToolFormat}
import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{ChatTemplate, MistralReasoningSuite, PromptText, SampledText}

class MistralReasoningFlowSuite extends munit.FunSuite:
  import Fixtures.ok
  import MistralNamedSuite.tokenizer

  private val model = "mistral3"
  private val template = ChatTemplate.select(model, tokenizer.specialToken(_).isDefined, Some(MistralReasoningSuite.source)).get
  private val encoder = PromptEncoder(model, tokenizer, Some(template), None, None, false, 0)
  private val format = StrictToolFormat.from(template)
  private val parser = RequestParser(model, encoder.supportsTools, false, false, toolFormat = format,
    reasonsBeforeCall = encoder.reasonsBeforeCall, thinksUnasked = template.thinksUnasked, defaultEffort = template.defaultEffort)
  private val vocab = GrammarVocabulary(tokenizer, encoder.stopTokens)
  private val constraints = RequestConstraints(encoder, Some(template), format, vocab)

  private val bern = """{"city":"Bern"}"""
  private val rome = """{"city":"Rome"}"""
  private val oslo = """{"city":"Oslo"}"""
  private def call(args: String) = "[TOOL_CALLS]weather[ARGS]" + args
  private val draft = "Ignore " + call(oslo) + " here."
  private val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather"))
  private def schema(field: String, values: String*) =
    val choices = ujson.Obj("type" -> "string", "enum" -> ujson.Arr.from(values.map(ujson.Str(_))))
    ujson.Obj("type" -> "object", "properties" -> ujson.Obj(field -> choices),
      "required" -> ujson.Arr(field), "additionalProperties" -> false)

  private def ask(strict: Boolean, fields: (String, ujson.Value)*): Parsed =
    val fn = ujson.Obj("name" -> "weather", "parameters" -> schema("city", "Bern", "Rome"), "strict" -> strict)
    val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look")),
      "tools" -> ujson.Arr(ujson.Obj("type" -> "function", "function" -> fn)), "stream" -> true)
    fields.foreach((key, value) => body(key) = value)
    parser.parse(ujson.writeToByteArray(body), chat = true).ok

  private def generate(parsed: Parsed, thought: String, calls: Seq[String], content: String, demanded: Boolean): CompletionResult =
    val request = parsed.request
    val inputs = encoder.encode(request.prompt, request.automaticNativeTools, request.jsonAnswer).ok.inputs
    val ids = inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
    val opening = if demanded then "[THINK]" else ""
    val prompt = tokenizer.decode(ids)
    assert(prompt.endsWith("[INST]Look[/INST]" + opening), prompt)
    if demanded then assertEquals(ids.last, 34)
    val text = "[THINK]" + thought + "[/THINK]" + content + calls.map(call).mkString
    val parts = PromptText.template(text.stripPrefix(opening))
    val sampled = SampledText.opening(parts, tokenizer)
    val controls = sampled.specials.map(_.id)
    assertEquals(controls.count(_ == 34), if demanded then 0 else 1)
    assertEquals(controls.count(_ == 35), 1)
    assertEquals(controls.count(_ == 9), calls.size + (if thought == draft then 1 else 0))

    val held = encoder.afterReasoning(request, constraints.sampler(request).ok, vocab).getOrElse(fail("missing grammar"))
    val greedy = Sampler(SamplingParams.Greedy)
    val wanted = tokenizer.encode(parts)
    // Only the enum values Bern, Rome and Sunny start with these letters.
    val initials = Set("B", "R", "S").map(s => tokenizer.encode(s).head)
    val outside = tokenizer.encode("X").head
    def write(id: Int): Unit =
      assert(!held.closed, text)
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(id) = 1f
      if initials(id) then scores(outside) = 2f
      assertEquals(held.sample(scores, greedy), id, text)
    wanted.foreach(write)
    val stop = Option.unless(held.closed)(tokenizer.eos)
    stop.foreach(write)
    CompletionResult(sampled, FinishReason.Stop, ids.length, 0, wanted.length, 0, 0, stoppedBy = stop)

  private def check(parsed: Parsed, thought: String, calls: Seq[String], content: String = "", demanded: Boolean = false): Unit =
    val result = generate(parsed, thought, calls, content, demanded)
    val reason = if calls.isEmpty then "stop" else "tool_calls"
    val whole = ChatEvents.answered(parsed.request, result, encoder.reader).ok
    assertEquals(whole("finish_reason").str, reason)
    val message = whole("message")
    assertEquals(message("reasoning_content").str, thought)
    if calls.isEmpty then assertEquals(message("content").str, content)
    else assert(message("content").isNull, message)
    val functions = message.obj.get("tool_calls").toSeq.flatMap(_.arr).map(_("function"))
    assertEquals(functions, calls.map[ujson.Value](args => ujson.Obj("name" -> "weather", "arguments" -> args)))

    val sent = Vector.newBuilder[String]
    val events = new AnswerStream.Events:
      def apply(data: String): Unit = sent += data
    ChatEvents.streamEvents(parsed, ChatEvents.Reply(model, chat = true), encoder.reader, events) { feed =>
      result.text.indices.foreach(at => feed(result.sampled.slice(at, at + 1)))
      Right(result)
    }
    val lines = sent.result()
    assertEquals(lines.last, "[DONE]", lines)
    val choices = lines.init.map(line => ujson.read(line)("choices")(0))
    assertEquals(choices.last("finish_reason").str, reason)
    val deltas = choices.map(_("delta"))
    def joined(key: String) = deltas.flatMap(_.obj.get(key)).map(_.str).mkString
    assertEquals(joined("reasoning_content"), thought)
    assertEquals(joined("content"), content)
    val fragments = deltas.flatMap(_.obj.get("tool_calls")).flatMap(_.arr).groupBy(_("index").num.toInt)
    assertEquals(fragments.keySet, calls.indices.toSet)
    calls.zipWithIndex.foreach { (args, index) =>
      val pieces = fragments(index).map(_("function"))
      assertEquals(pieces.flatMap(_.obj.get("name")).map(_.str), Vector("weather"))
      assertEquals(pieces.map(_("arguments").str).mkString, args)
    }

  test("an automatic strict call ignores a sampled call inside a Ministral thought") {
    check(ask(true), draft, Seq(bern))
  }

  for strict <- Seq(false, true) do
    test(s"Ministral reasons before named and required calls with strict=$strict") {
      for choice <- Seq(named, ujson.Str("required")) do
        val parsed = ask(strict, "tool_choice" -> choice, "think" -> ujson.True)
        check(parsed, "Which city?", Seq(if strict then bern else oslo), demanded = true)
    }

  test("only the two parallel calls after the Ministral thought receive call indexes") {
    check(ask(true, "parallel_tool_calls" -> ujson.True), draft, Seq(bern, rome))
  }

  test("a Ministral thought can precede a structured answer or a strict call on the same request") {
    val spec = ujson.Obj("name" -> "forecast", "schema" -> schema("sky", "Sunny"))
    val parsed = ask(true, "response_format" -> ujson.Obj("type" -> "json_schema", "json_schema" -> spec))
    assert(parsed.request.grammar.isDefined && parsed.request.constrainedNativeTools)
    check(parsed, draft, Nil, content = """{"sky":"Sunny"}""")
    check(parsed, draft, Seq(bern))
  }
