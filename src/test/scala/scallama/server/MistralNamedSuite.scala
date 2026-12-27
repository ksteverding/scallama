package scallama.server

import scallama.{CompletionResult, FinishReason, Fixtures, MadeUpGguf, PromptEncoder, StrictToolFormat}
import scallama.tokenizer.{ChatTemplate, PromptText, SampledText, Tokenizer}

object MistralNamedSuite:

  // Ministral-3-3B-Instruct-2512 control IDs, with single characters for ordinary text.
  val tokenizer =
    import MadeUpGguf.Meta
    val controls = Seq("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
      "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]", "[IMG_END]",
      "[PREFIX]", "[MIDDLE]", "[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[TOOL_CONTENT]") ++
      (20 until 24).map(i => s"<SPECIAL_$i>") ++ Seq("[AUDIO]", "[BEGIN_AUDIO]") ++
      (26 until 32).map(i => s"<SPECIAL_$i>") ++ Seq("[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]")
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ')).map(_.toString)
    val metadata = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.pre" -> Meta.Str("tekken"),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(1), "tokenizer.ggml.eos_token_id" -> Meta.Num(2),
      "tokenizer.ggml.tokens" -> Meta.Strings(controls ++ letters),
      "tokenizer.ggml.token_type" -> Meta.Ints(controls.map(_ => 3) ++ letters.map(_ => 1)))
    MadeUpGguf.withFile(metadata, Nil)(Tokenizer.fromGguf)

class MistralNamedSuite extends munit.FunSuite:
  import Fixtures.ok
  import MistralNamedSuite.tokenizer

  private val model = "mistral3"
  private val calls = "[SYSTEM_PROMPT][/SYSTEM_PROMPT][INST][/INST][AVAILABLE_TOOLS]{{ tools }}[/AVAILABLE_TOOLS]" +
    "[TOOL_RESULTS]{{ result }}[/TOOL_RESULTS]{{- '[TOOL_CALLS]' }}{{- name ~ '[ARGS]' ~ arguments }}"
  private val template = ChatTemplate.select(model, tokenizer.specialToken(_).isDefined, Some(calls)).get
  private val encoder = PromptEncoder(model, tokenizer, Some(template), None, None, false, 0)
  private val parser = RequestParser(model, encoder.supportsTools, false, false,
    toolFormat = StrictToolFormat.from(template), reasonsBeforeCall = encoder.reasonsBeforeCall)

  private def ask(stream: Boolean): Parsed =
    val tools = Seq("f", "g").map(name => ujson.Obj("type" -> "function", "function" -> ujson.Obj(
      "name" -> name, "parameters" -> ujson.Obj("type" -> "object"))))
    val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look")),
      "tools" -> tools, "tool_choice" -> ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "f")),
      "think" -> false, "stream" -> stream)
    val parsed = parser.parse(body, chat = true).ok
    assert(!parsed.request.constrainedNativeTools && parsed.request.grammar.isEmpty)
    parsed

  private def retry(parsed: Parsed, name: String): CompletionResult =
    val inputs = encoder.encode(parsed.request.prompt).ok.inputs
    val prompt = tokenizer.decode(inputs.map(_.fold(identity)((_, _) => fail("unexpected media"))))
    assert(prompt.endsWith("[TOOL_CALLS]f[ARGS]"), prompt)
    val parts = PromptText.template(s"oops}[TOOL_CALLS]${name}[ARGS]{}")
    val sampled = SampledText.opening(parts, tokenizer)
    assertEquals(sampled.specials.map(_.id), Vector(9, 32))
    CompletionResult(sampled, FinishReason.Stop, inputs.length, 0, tokenizer.encode(parts).length, 0, 0, stoppedBy = Some(2))

  test("after malformed arguments for f, a whole Mistral answer can retry f but cannot substitute g") {
    val parsed = ask(stream = false)
    def answer(name: String) = ChatEvents.answered(parsed.request, retry(parsed, name), encoder.reader)
    val accepted = answer("f").ok
    assertEquals(accepted("finish_reason").str, "tool_calls")
    assertEquals(accepted("message")("tool_calls").arr.map(_("function")).toList,
      List[ujson.Value](ujson.Obj("name" -> "f", "arguments" -> "{}")))
    val wrong = answer("g")
    assertEquals(wrong.left.toOption.map(e => (e.status, e.code)), Some((500, "tool_call_missing")), wrong)
  }

  test("a split Mistral opener after malformed arguments for f never sends a call to g") {
    val parsed = ask(stream = true)
    for name <- Seq("f", "g") do
      val result = retry(parsed, name)
      val opening = result.sampled.specials.head
      for cut <- opening.from to opening.until do
        val sent = Vector.newBuilder[String]
        val events = new AnswerStream.Events:
          def apply(data: String): Unit = sent += data
        ChatEvents.streamEvents(parsed, ChatEvents.Reply(model, chat = true), encoder.reader, events) { feed =>
          feed(result.sampled.slice(0, cut))
          feed(result.sampled.slice(cut, result.text.length))
          Right(result)
        }
        val lines = sent.result()
        val chunks = lines.filterNot(_ == "[DONE]").map(line => ujson.read(line))
        val choices = chunks.flatMap(_.obj.get("choices")).flatMap(_.arr)
        val functions = choices.flatMap(_("delta").obj.get("tool_calls")).flatMap(_.arr).map(_("function"))
        val names = functions.flatMap(_.obj.get("name")).map(_.str)
        if name == "f" then
          assertEquals(names, Vector("f"), cut)
          assertEquals(functions.map(_("arguments").str).mkString, "{}", cut)
          assertEquals(choices.last("finish_reason").str, "tool_calls", cut)
          assertEquals(lines.last, "[DONE]", cut)
        else
          assert(!names.contains("g"), clues(cut, lines))
          assert(!lines.contains("[DONE]"), cut)
          assertEquals(chunks.last("error")("code").str, "tool_call_missing", cut)
  }
