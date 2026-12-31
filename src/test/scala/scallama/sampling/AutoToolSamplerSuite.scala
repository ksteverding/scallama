package scallama.sampling

import scallama.{CompletionRequest, Encoded, Fixtures, Job, Metrics, Prompt}
import scallama.gguf.GgufFile
import scallama.model.ModelStore
import scallama.tokenizer.{ChatTemplate, ResponseEvent, ResponseReader, Tokenizer, Utf8Assembler}
import java.nio.charset.StandardCharsets.UTF_8
import scala.util.Using

class AutoToolSamplerSuite extends munit.FunSuite:
  private def bytes(s: String) = s.getBytes(UTF_8)
  private def parameters(key: String, kind: String): JsonGrammar =
    JsonGrammar.compile(ujson.Obj("type" -> "object", "properties" -> ujson.Obj(key -> ujson.Obj("type" -> kind)),
      "required" -> ujson.Arr(key))).fold(fail(_), identity)
  private val tools = Map("find" -> parameters("city", "string"), "finder" -> parameters("id", "integer"))
  private val qwen = ChatTemplate.Qwen3
  private val llama = ChatTemplate.Llama3
  private def initial(t: ChatTemplate) = AutoToolGrammar(t, tools, thinking = false).get

  private def checkSplits(t: ChatTemplate, text: String, closed: Boolean): Unit =
    val input = bytes(text)
    for split <- 0 to input.length do
      val end = initial(t).step(input.take(split)).flatMap(_.step(input.drop(split)))
      assert(end.exists(s => s.canStop && s.closed == closed), clues(split, text))

  test("Qwen3 selects each shared-prefix name and enforces its own argument schema") {
    val head = "Let me check.\n<tool_call>\n"
    val city = """{"name": "find", "arguments": {"city":"雪</tool_call>"}}"""
    val id = """{ "name" : "finder" , "arguments" : {"id":-12} }"""
    for payload <- Seq(city, id) do checkSplits(qwen, head + payload + "\n</tool_call>", true)
    val inside = initial(qwen).step(bytes(head)).get
    for bad <- Seq(city.replace("find", "finder"), id.replace("finder", "find"), id.replace("finder", "other"),
        id.replace("arguments", "parameters"), id.replace("-12", "true"), city + "</tool_call>junk") do
      assertEquals(inside.step(bytes(bad)), None, bad)
    for prefix <- Seq(head, head + id, head + city + "</tool_ca") do
      assert(initial(qwen).step(bytes(prefix)).exists(s => !s.canStop && !s.closed), prefix)
  }

  test("Qwen reasoning and cancelled marker prefixes retain the text branch") {
    val text = "I wrote <tool_ca, not a call. <think>consider <tool_call>bad</tool_call></think> OK"
    checkSplits(qwen, text, false)
    checkSplits(qwen, "<tool_ca", false)
    val call = """<tool_call>{"name":"find","arguments":{"city":"Zürich"}}</tool_call>"""
    checkSplits(qwen, text + call, true)
    val thinking = AutoToolGrammar(ChatTemplate.Qwen3Thinking, tools, thinking = false).get
    assert(thinking.step(bytes("<tool_call>bad</tool_call>")).exists(_.canStop))
    assert(thinking.step(bytes("plan</think>" + call)).exists(_.closed))
    assertEquals(initial(qwen).step(bytes("<tool_call>bad")), None)
  }

  test("Llama distinguishes a native first key or python tag from literal text") {
    val valid = """{"name":"finder","parameters":{"id":123}}"""
    for call <- Seq(valid, " \n<|python_tag|>\t" + valid, valid.replace("\"name\"", "\"function\""),
        " <think>{\"name\":invalid}</think>" + valid, "</think>" + valid) do
      checkSplits(llama, call, true)
    for text <- Seq("""{"year":2026}""", """{"nameplate":4}""", """{"year":2,"name":"finder","parameters":{"bad":0}}""",
        "explain <think>private</think>" + valid, "explain " + valid, "{\"nam", "<|python_t") do
      checkSplits(llama, text, false)
    for bad <- Seq(valid.replace("finder", "missing"), valid.replace("finder", "find"), valid + " junk", "<|python_tag|>x") do
      assertEquals(initial(llama).step(bytes(bad)), None, bad)
    assert(initial(llama).step(bytes("{\"name\"")).exists(!_.canStop))
  }

  for (model, template) <- Seq("qwen3:0.6b" -> qwen, "llama3.2:1b" -> llama) do
    test(s"$model token bytes and the native reader agree on text, reasoning and argument boundaries") {
      val path = ModelStore.resolve(model).toOption
      assume(path.isDefined, s"requires the local $model tokenizer")
      val tokenizer = Using.resource(GgufFile.open(path.get))(Tokenizer.fromGguf)
      val offered = tools.keys.toSeq.map(n => ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> n)))
      def run(text: String, call: Boolean): Seq[ResponseEvent] =
        val reader = ResponseReader(template, false, offered).automatic
        val utf8 = Utf8Assembler()
        val out = Vector.newBuilder[ResponseEvent]
        val end = tokenizer.encode(text).foldLeft(initial(template)) { (here, token) =>
          val payload = tokenizer.bytes(token)
          out ++= reader.feed(utf8.feed(payload))
          here.step(payload).getOrElse(fail(s"rejected token $token of $text"))
        }
        assert(end.canStop && end.closed == call)
        out.result() ++ reader.feed(utf8.flush()) ++ reader.finish()
      val args = """{"city":"雪</tool_call>"}"""
      val call =
        if template == llama then s"""<think>ignore <tool_call></think><|python_tag|>{"name":"find","parameters":$args}"""
        else s"""<think>ignore <tool_call></think><tool_call>{"name":"find","arguments":$args}</tool_call>"""
      val pieces = run(call, true)
      assertEquals(pieces.collect { case ResponseEvent.CallStart(name) => name }, Seq("find"))
      assertEquals(pieces.collect { case ResponseEvent.Arguments(text) => text }.mkString, args)
      assertEquals(pieces.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true))
      assertEquals(pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString, "ignore <tool_call>")
      val plain = """{"year":2026,"name":"unchecked","parameters":{"bad":1}}"""
      val answer = run(plain, false)
      assertEquals(answer.collect { case ResponseEvent.Content(s) => s }.mkString, plain)
      assert(!answer.exists { case ResponseEvent.CallStart(_) | ResponseEvent.Calls(_) => true; case _ => false })
    }

  /** Ordinary tokens include complete cross-boundary pieces and many higher-ranked illegal
    * alternatives. Native markers also have dedicated special IDs, as in a GGUF vocabulary.
    */
  private class Vocabulary(ordinary: Seq[String]) extends GrammarVocabulary:
    val tokens = (ordinary ++ AutoToolGrammar.markers ++ Seq("<EOS>", "<reserved>")).toVector
    def id(s: String): Int = tokens.indexOf(s).ensuring(_ >= 0)
    val stops = Set(id("<EOS>"))
    def vocabSize = tokens.size
    def bytes(id: Int) = tokens(id).getBytes(UTF_8)
    def isSpecial(id: Int) = id >= ordinary.size
    def specialToken(s: String) = Option.when(tokens.contains(s))(id(s)).filter(isSpecial)

  test("sampling masks EOS inside calls, special markers cross modes and requests stay independent") {
    val start = """{"name":"find"""
    val a = """","arguments":{"city":"Bern"}}"""
    val b = """er","arguments":{"id":1}}"""
    val wrong = """er","arguments":{"city":"Bern"}}"""
    val illegal = (0 until 48).map(i => s"!$i")
    val vocab = Vocabulary(Seq("hello", start, a, b, wrong, "hello<tool_call>bad") ++ illegal)
    val greedy = Sampler(SamplingParams.Greedy)
    def fresh() = ConstrainedSampler.automatic(vocab, qwen, tools, false).get
    def sample(s: ConstrainedSampler, expected: String, higher: Seq[String] = Nil): Unit =
      val logits = Array.fill(vocab.vocabSize)(-50f)
      logits(vocab.id(expected)) = 1f
      higher.foreach(bad => logits(vocab.id(bad)) = 10f)
      assertEquals(s.sample(logits, greedy), vocab.id(expected), clues(expected, higher))
    val first = fresh()
    val second = fresh()
    val prose = fresh()
    sample(prose, "hello", Seq("hello<tool_call>bad", "<reserved>"))
    sample(prose, "<EOS>")
    for s <- Seq(first, second) do
      sample(s, "<tool_call>")
      sample(s, start, illegal :+ "<EOS>")
    sample(first, a, Seq(wrong, "<EOS>"))
    sample(second, b, illegal ++ Seq(wrong, "<EOS>"))
    assert(!first.closed && !second.closed)
    sample(first, "</tool_call>", illegal :+ "<EOS>")
    assert(first.closed && !second.closed)
    sample(second, "</tool_call>")
    assert(second.closed)
  }

  test("top-k samples both tool names when only one is among the 32 highest logits") {
    val illegal = (0 until 31).map(i => s"!$i")
    val names = Seq("find", "finder")
    val vocab = Vocabulary(illegal ++ names)
    val logits = Array.fill(vocab.vocabSize)(-1f)
    illegal.foreach(token => logits(vocab.id(token)) = 1f)
    val ids = names.map(vocab.id)
    ids.foreach(id => logits(id) = 0f)
    val seed = 42L
    val reference = new scala.util.Random(seed)
    val expected = Seq.fill(8)(if reference.nextDouble() < 0.5 then ids.head else ids.last)
    assertEquals(expected.toSet, ids.toSet)
    val sampler = Sampler(SamplingParams(temperature = 1f, topK = 2, topP = 1f, seed = Some(seed)))
    val draws = Seq.fill(8) {
      val call = ConstrainedSampler.automatic(vocab, qwen, tools, thinking = false, required = true).get
      call.sample(logits, sampler)
    }
    assertEquals(draws, expected)
  }

  test("a cancelled job drops pending tool bytes and a new request starts in text") {
    assume(Fixtures.quantized.isDefined, "requires the local Qwen3 tokenizer")
    val tokenizer = Tokenizer.fromGguf(Fixtures.quantized.get)
    val vocab = GrammarVocabulary(tokenizer, Set(tokenizer.eos))
    val partial = ConstrainedSampler.automatic(vocab, qwen, tools, false).get
    val shown = new StringBuilder
    val job = Job(CompletionRequest(Prompt.Raw("")), Encoded(Array.empty, Nil), s => { shown ++= s.text; () },
      Metrics(), tokenizer, constrained = Some(partial))
    val greedy = Sampler(SamplingParams.Greedy)
    def feed(s: ConstrainedSampler, piece: String, consume: Int => Unit): Unit =
      val logits = Array.fill(tokenizer.vocabSize)(-50f)
      for id <- tokenizer.encode(piece) do
        logits(id) = 50f
        val sampled = s.sample(logits, greedy)
        assertEquals(sampled, id)
        consume(sampled)
        logits(id) = -50f
    feed(partial, """<tool_call>{"name":"finder","arguments":{""", id => { job.accept(id); () })
    assert(!partial.closed)
    assert(job.result.cancel(false))
    job.handOn()
    assertEquals(shown.result(), "")
    val next = ConstrainedSampler.automatic(vocab, qwen, tools, false).get
    feed(next, "ordinary answer", _ => ())
    assert(!next.closed)
  }
