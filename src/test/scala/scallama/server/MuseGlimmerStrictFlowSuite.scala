package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.time.LocalDate
import scallama.*
import scallama.MadeUpGguf.Meta
import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{PromptText, SampledText, Tokenizer}
import scallama.tokenizer.templates.MuseGlimmer
import MuseGlimmer.{Eom, Eot, Message}

/** Turns of Muse Glimmer from the request through the sampler to what a client gets, with a vocabulary of single characters. */
class MuseGlimmerStrictFlowSuite extends munit.FunSuite:
  import Fixtures.ok

  // The published files name this one as the end token, and the chat template another.
  private val endOfText = "<|end_of_text|>"
  private val template = MuseGlimmer.fromTemplate(None, () => LocalDate.of(2026, 12, 25))
  private val tokenizer: Tokenizer =
    val specials = MuseGlimmer.frameTokens :+ endOfText
    val words = (33 to 126).map(_.toChar.toString) ++ Seq("Ġ", "Ċ") ++ specials
    MadeUpGguf.withFile(Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(words),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(words.size - specials.size)(1) ++ specials.map(_ => 3)),
      "tokenizer.ggml.pre" -> Meta.Str("inkling2"),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(words.indexOf(endOfText)),
    ), Nil)(Tokenizer.fromGguf)
  private val encoder = PromptEncoder("muse", tokenizer, Some(template), None, None, false, 0)
  private val vocab = GrammarVocabulary(tokenizer, encoder.stopTokens)
  private val format = StrictToolFormat.from(template)
  private val constraints = RequestConstraints(encoder, Some(template), format, vocab)
  private val parser = RequestParser("muse", true, false, false, toolFormat = format, defaultEffort = template.defaultEffort)

  private def record(field: String, kind: String) = ujson.Obj("type" -> "object", "properties" -> ujson.Obj(field -> ujson.Obj("type" -> kind)),
    "required" -> ujson.Arr(field), "additionalProperties" -> false)
  private def function(name: String, schema: ujson.Value) =
    ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "strict" -> true, "parameters" -> schema))
  private val tools = ujson.Arr(function("weather", record("city", "string")), function("clock", record("zone", "string")))
  private val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather"))
  private val schema = ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "answer", "schema" -> record("rain", "boolean")))

  private def ask(fields: (String, ujson.Value)*): CompletionRequest =
    val body = ujson.Obj.from(Seq[(String, ujson.Value)]("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look")), "tools" -> tools) ++ fields)
    parser.parse(body.render().getBytes(UTF_8), chat = true).ok.request

  private def call(name: String, field: String, value: String) =
    s"$Message<atem:function_calls>\n<atem:invoke name=\"$name\">\n<atem:parameter name=\"$field\">$value</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"

  /** What the engine returns when the model wants to write `text` and `stop`, and may. */
  private def written(request: CompletionRequest, text: String, stop: String = Eot): CompletionResult =
    val held = encoder.afterReasoning(request, constraints.sampler(request).ok, vocab).get
    for token <- tokenizer.encode(PromptText.template(text + stop)) do
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(token) = 1f
      assertEquals(tokenizer.decode(Array(held.sample(scores, Sampler(SamplingParams.Greedy)))), tokenizer.decode(Array(token)), text)
    CompletionResult(SampledText.opening(PromptText.template(text), tokenizer), FinishReason.Stop, 1, 0, 3, 0, 0, stoppedBy = tokenizer.specialToken(stop))

  /** The message a chat client gets. */
  private def answered(request: CompletionRequest, text: String, stop: String = Eot): ujson.Value =
    ChatEvents.answered(request, written(request, text, stop), encoder.reader).ok("message")

  private def calls(message: ujson.Value): Seq[(String, ujson.Value)] =
    message("tool_calls").arr.toSeq.map(c => c("function")("name").str -> ujson.read(c("function")("arguments").str))

  private val bern = "weather" -> ujson.Obj("city" -> "Bern")
  private val utc = "clock" -> ujson.Obj("zone" -> "UTC")

  test("an automatic, a required and a named call reach the client, whichever end token closes the turn") {
    val bernCall = call("weather", "city", "Bern")
    for stop <- Seq(Eot, endOfText) do
      assertEquals(calls(answered(ask(), " to=self" + Message + "Which?" + Eom + "<|start|>assistant to=weather" + bernCall, stop)), Seq(bern))
      for choice <- Seq[ujson.Value](named, "required") do
        val request = ask("tool_choice" -> choice, "parallel_tool_calls" -> false)
        assertEquals(calls(answered(request, "Hm." + Eom + "<|start|>assistant to=weather" + bernCall, stop)), Seq(bern))
  }

  test("two calls of one turn reach the client") {
    val text = " to=weather" + call("weather", "city", "Bern") + Eom + "<|start|>assistant to=clock" + call("clock", "zone", "UTC")
    assertEquals(calls(answered(ask("parallel_tool_calls" -> true), text)), Seq(bern, utc))
  }

  for (prefix, preferred, allowed) <- Seq(("", "Y", "{"), ("{\"rain\":", "0", "t")) do
    test(s"beside tools the answer schema masks a higher score for '$preferred' after '$prefix'") {
      val request = ask("response_format" -> schema)
      val held = encoder.afterReasoning(request, constraints.sampler(request).ok, vocab).get
      val greedy = Sampler(SamplingParams.Greedy)
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      for token <- tokenizer.encode(PromptText.template(s" to=user$Message$prefix")) do
        scores(token) = 1f
        assertEquals(held.sample(scores, greedy), token)
        scores(token) = 0f
      scores(tokenizer.encode(preferred).head) = 2f
      val expected = tokenizer.encode(allowed).head
      scores(expected) = 1f
      assertEquals(held.sample(scores, greedy), expected)
    }

  test("beside tools an answer held to a schema is that JSON alone") {
    val request = ask("response_format" -> schema)
    assertEquals(answered(request, s" to=user$Message{\"rain\":true}")("content").str, "{\"rain\":true}")
    val comment = s" to=commentary${Message}One moment.$Eom<|start|>assistant"
    assertEquals(calls(answered(request, comment + " to=weather" + call("weather", "city", "Bern"))), Seq(bern))
    val turn = comment + s" to=user$Message{\"rain\":true}"
    val message = answered(request, turn)
    assertEquals((message("content").str, message("commentary").str), ("{\"rain\":true}", "One moment."))
    def whole(writer: AnswerStream.WholeWriter) = AnswerStream.answer(writer, request, encoder.reader)(asked => Right(written(asked, turn))).ok
    assertEquals(whole(MessagesEvents.Writer(MessagesEvents.Reply("muse", None, 0)))("content").arr.map(_("text").str).toSeq, Seq("{\"rain\":true}"))
    val output = whole(ResponsesEvents.Writer(ResponsesEvents.Reply("muse"), Map.empty))("output").arr
    assertEquals(output.flatMap(_("content").arr.map(_("text").str)).toSeq, Seq("{\"rain\":true}"))
  }
