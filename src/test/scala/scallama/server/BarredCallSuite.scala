package scallama.server

import scallama.{CompletionRequest, CompletionResult, FinishReason, MadeUpGguf, Prompt, PromptEncoder, Rejection, StrictToolFormat}
import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{ChatTemplate, ResponseReader, SampledText, Tokenizer}
import scallama.tokenizer.templates.Harmony
import java.nio.charset.StandardCharsets.UTF_8
import scala.collection.mutable.ArrayBuffer

/** `tool_choice` of `none`: the prompt keeps its tools, so that such a request in the middle of a
  * conversation shares its cache, and the client gets no call.
  */
class BarredCallSuite extends munit.FunSuite:
  private val tool = ujson.read("""{"type":"function","function":{"name":"look","parameters":{"type":"object","properties":{"at":{"type":"string"}}}}}""")
  private val question = """{"role":"user","content":"What is in the box?"}"""
  private def parse(messages: String, fields: (String, ujson.Value)*): CompletionRequest =
    val body = ujson.Obj.from(Seq("messages" -> ujson.read(s"[$messages]"), "tools" -> ujson.Arr(tool)) ++ fields)
    RequestParser("test", true, false, false, toolFormat = StrictToolFormat.QwenJson).parse(body.render().getBytes(UTF_8), chat = true)
      .fold(refusal => fail(refusal.message), _.request)
  private def barred(fields: (String, ujson.Value)*) = parse(question, (("tool_choice" -> ujson.Str("none")) +: fields)*)

  private val reader: Prompt.Chat => ResponseReader = chat => ResponseReader(ChatTemplate.Qwen3, chat.thinking, chat.tools)
  private val call = """<tool_call>
    |{"name": "look", "arguments": {"at": "box"}}
    |</tool_call>""".stripMargin
  private def completed(text: String) = CompletionResult(text, FinishReason.Stop, 9, 0, 4, 1, 2)

  /** The content, the calls and the finish reason of an answer, whole and streamed, and how often the model was asked again. */
  private def answers(first: String, second: String = "A lamp."): Seq[(String, Boolean, String, Int)] =
    val request = barred()
    val asked = ArrayBuffer.empty[CompletionRequest]
    val (kept, result) = ChatEvents.recovered(request, completed(first), reader, r => { asked += r; Right(completed(second)) }).fold(r => fail(r.message), identity)
    val choice = ChatEvents.answered(kept, result, reader).fold(r => fail(r.message), identity)
    val whole = (choice("message")("content").str, choice("message").obj.contains("tool_calls"), choice("finish_reason").str, asked.size)
    assert(asked.forall(_.prompt match { case chat: Prompt.Chat => chat.tools.isEmpty; case _ => false }))

    val lines = ArrayBuffer.empty[String]
    var again = 0
    def send(text: String)(feed: SampledText => Unit): Either[Rejection, CompletionResult] =
      text.grouped(5).foreach(part => feed(SampledText(part)))
      Right(completed(text))
    ChatEvents.streamEvents(Parsed(request, stream = true, includeUsage = false), ChatEvents.Reply("test", chat = true), reader, line => lines += line,
      Some(feed => { again += 1; send(second)(feed) }))(send(first))
    val choices = lines.toSeq.filter(_ != "[DONE]").map(ujson.read(_)("choices")(0))
    val streamed = (choices.flatMap(_("delta").obj.get("content")).map(_.str).mkString, choices.exists(_("delta").obj.contains("tool_calls")),
      choices.last("finish_reason").str, again)
    Seq(whole, streamed)

  private def withTokenizer(controls: Seq[String])(body: Tokenizer => Unit): Unit =
    import MadeUpGguf.Meta
    // GPT-2 spells a space, a newline and a tab as Ġ, Ċ and ĉ.
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ', 'ĉ')).map(_.toString)
    val special = "<eos>" +: controls
    val metadata = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(special ++ letters), "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(special.size)(3) ++ Seq.fill(letters.size)(1)))
    MadeUpGguf.withFile(metadata, Nil)(file => body(Tokenizer.fromGguf(file)))

  test("an answer in words goes out as it is") {
    assertEquals(answers("Nothing at all."), Seq.fill(2)(("Nothing at all.", false, "stop", 0)))
  }

  test("a call alone is asked for again without the tools, and one behind words is left out") {
    assertEquals(answers(call), Seq.fill(2)(("A lamp.", false, "stop", 1)))
    for (content, calls, finish, again) <- answers("Let me look.\n" + call) do
      assertEquals((content.trim, calls, finish, again), ("Let me look.", false, "stop", 0))
  }

  test("a schema for the answer holds without a word on the tools") {
    val request = barred("response_format" -> ujson.Obj("type" -> "json_object"))
    assert(request.bareJson && request.grammar.isDefined && !request.constrainedNativeTools)
    // Nothing is to lead such an answer past its first token.
    assertEquals(request.prompt match { case chat: Prompt.Chat => chat.tools; case _ => Seq(tool) }, Nil)
  }

  test("a model without a format for tools still answers such a request") {
    val body = ujson.Obj("messages" -> ujson.read(s"[$question]"), "tools" -> ujson.Arr(tool), "tool_choice" -> "none")
    val parsed = RequestParser("test", false, false, false).parse(body.render().getBytes(UTF_8), chat = true)
    assertEquals(parsed.map(_.request.prompt).map { case chat: Prompt.Chat => chat.tools; case _ => Seq(tool) }, Right(Nil))
  }

  test("the prompt begins as the conversation did, and Llama 3 leaves out tools it has no place for") {
    withTokenizer(Nil) { tokenizer =>
      for template <- Seq(ChatTemplate.Qwen3, ChatTemplate.Llama3) do
        val encoder = PromptEncoder("made up", tokenizer, Some(template), None, None, stableHistory = false, videoRoom = 0)
        def text(request: CompletionRequest) = encoder.encode(request.prompt).fold(r => fail(r.message), e => tokenizer.decode(e.inputs.map(_.fold(identity)((_, _) => -1))))
        assertEquals(text(barred()), text(parse(question)), template.toString)
      val llama = PromptEncoder("made up", tokenizer, Some(ChatTemplate.Llama3), None, None, stableHistory = false, videoRoom = 0)
      val begun = """{"role":"assistant","content":"Hello."},""" + question
      assert(llama.encode(parse(begun).prompt).isLeft)
      assert(llama.encode(parse(begun, "tool_choice" -> ujson.Str("none")).prompt).isRight)
    }
  }

  test("Harmony reasons among its tools and is then led into its answer, which no call can follow") {
    withTokenizer(Harmony.frameTokens) { tokenizer =>
      val encoder = PromptEncoder("made up", tokenizer, Some(Harmony.fromTemplate(None)), None, None, stableHistory = false, videoRoom = 0)
      def text(request: CompletionRequest) = encoder.encode(request.prompt).fold(r => fail(r.message), e => tokenizer.decode(e.inputs.map(_.fold(identity)((_, _) => -1))))
      assertEquals(text(barred()), text(parse(question)) + "<|channel|>analysis<|message|>")

      val led = encoder.afterReasoning(barred(), None, GrammarVocabulary(tokenizer, encoder.stopTokens)).getOrElse(fail("nothing leads the model"))
      assertEquals(encoder.afterReasoning(parse(question), None, GrammarVocabulary(tokenizer, encoder.stopTokens)), None)
      def id(text: String) = tokenizer.specialToken(text).get
      /** What is sampled where the model wants these most, the first above all. */
      def wanting(ids: Int*): Int =
        val scores = Array.fill(tokenizer.vocabSize)(0f)
        ids.reverse.zipWithIndex.foreach((id, i) => scores(id) = 1f + i)
        led.sample(scores, Sampler(SamplingParams.Greedy))
      val word = tokenizer.encode("a").head
      assertEquals(wanting(id(Harmony.Call), id(Harmony.Channel), word), word)
      assertEquals(wanting(id(Harmony.End)), id(Harmony.End))
      val header = tokenizer.encode(scallama.tokenizer.PromptText.template("<|start|>assistant<|channel|>final<|message|>")).toSeq
      assertEquals(header.map(_ => wanting(id(Harmony.Call), word)), header)
      assertEquals(wanting(id(Harmony.Call), id(Harmony.End), id(Harmony.Start), word), word)
      assertEquals(wanting(id(Harmony.Call), id(Harmony.Return)), id(Harmony.Return))
    }
  }

  test("a call marker that is one token is not sampled where no call is taken") {
    withTokenizer(Seq("<tool_call>", "</tool_call>")) { tokenizer =>
      val vocabulary = GrammarVocabulary(tokenizer, Set(0))
      def held(template: ChatTemplate, request: CompletionRequest) =
        PromptEncoder("made up", tokenizer, Some(template), None, None, stableHistory = false, videoRoom = 0).afterReasoning(request, None, vocabulary)
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(tokenizer.specialToken("<tool_call>").get) = 2f
      scores(5) = 1f
      assertEquals(held(ChatTemplate.Qwen3, barred()).map(_.sample(scores, Sampler(SamplingParams.Greedy))), Some(5))
      assertEquals(held(ChatTemplate.Qwen3, parse(question)), None)
      assertEquals(held(ChatTemplate.Llama3, barred()), None)
    }
  }
