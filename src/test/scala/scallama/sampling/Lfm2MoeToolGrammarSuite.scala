package scallama.sampling

import scallama.{MadeUpGguf, PromptEncoder, RequestConstraints, StrictToolFormat}
import scallama.Fixtures.ok
import scallama.server.RequestParser
import scallama.tokenizer.{ChatTemplate, Tokenizer}
import java.nio.charset.StandardCharsets.UTF_8

class Lfm2MoeToolGrammarSuite extends munit.FunSuite:
  private val template = ChatTemplate.Lfm2Moe
  private val markers = Seq("<|tool_call_start|>", "<|tool_call_end|>", "<think>", "</think>", "<|im_end|>")
  private final class Vocabulary extends GrammarVocabulary:
    val vocabSize = 256 + markers.size + 1
    private val stop = vocabSize - 1
    val stops = Set(stop)
    def bytes(id: Int): Array[Byte] =
      if id < 256 then Array(id.toByte) else if id == stop then "<EOS>".getBytes(UTF_8) else markers(id - 256).getBytes(UTF_8)
    def isSpecial(id: Int) = id >= 256
    def specialToken(s: String) = Option.when(markers.contains(s))(256 + markers.indexOf(s)).filter(isSpecial)
    def encode(text: String): List[Int] =
      if text.isEmpty then Nil
      else markers.find(text.startsWith) match
        case Some(marker) => specialToken(marker).get :: encode(text.drop(marker.length))
        case None         => String.valueOf(text.head).getBytes(UTF_8).toList.map(_ & 255) ::: encode(text.tail)

  private val vocab = Vocabulary()
  private val greedy = Sampler(SamplingParams.Greedy)
  private val schema = ujson.read("""{"type":"object","properties":{
    "city":{"type":"string","enum":["Bern","Paris"]},
    "unit":{"type":"string","enum":["C","F"]},
    "days":{"type":"integer"}},"required":["city"],"additionalProperties":false}""")
  private val grammar = Lfm2MoeToolGrammar.compile(schema).fold(fail(_), identity)
  private val tools = Map("weather" -> grammar, "clock" -> Lfm2MoeToolGrammar.compile(ujson.Obj("type" -> "object", "properties" -> ujson.Obj(), "additionalProperties" -> false)).fold(fail(_), identity))

  private def prefer(sampler: ConstrainedSampler, id: Int): Int =
    val logits = Array.fill(vocab.vocabSize)(-50f)
    logits(id) = 50f
    sampler.sample(logits, greedy)
  private def drive(sampler: ConstrainedSampler, text: String): Unit =
    for id <- vocab.encode(text) do assertEquals(prefer(sampler, id), id, clues(text, id))
  private def refuses(sampler: ConstrainedSampler, char: Char): Unit =
    assertNotEquals(prefer(sampler, char.toInt), char.toInt, char.toString)

  test("named, required and automatic calls are held to offered names and schemas"):
    val named = ConstrainedSampler.lfm2Moe(vocab, tools, Some("weather"), multiple = false, required = false, inThought = true)
    drive(named, "city='Bern')]<|tool_call_end|>")
    assert(named.closed)
    val required = ConstrainedSampler.lfm2Moe(vocab, tools, None, multiple = false, required = true, inThought = true)
    drive(required, "weather(city='Paris', days=2)]<|tool_call_end|>")
    assert(required.closed)
    val auto = ConstrainedSampler.lfm2Moe(vocab, tools, None, multiple = false, required = false, inThought = true)
    drive(auto, "</think><|tool_call_start|>[clock()]<|tool_call_end|>")
    assert(auto.closed)

  test("required fields, extra fields and string enums are enforced"):
    def named = ConstrainedSampler.lfm2Moe(vocab, tools, Some("weather"), multiple = false, required = false, inThought = true)
    val missing = named
    assertNotEquals(prefer(missing, ')'.toInt), ')'.toInt)
    val extra = named
    drive(extra, "c")
    // "city" is the only declared name starting with c.
    drive(extra, "ity=")
    assertNotEquals(prefer(extra, 'x'.toInt), 'x'.toInt)
    val badCity = named
    drive(badCity, "city='")
    assertNotEquals(prefer(badCity, 'X'.toInt), 'X'.toInt)
    val badUnit = named
    drive(badUnit, "city='Bern', unit='")
    assertNotEquals(prefer(badUnit, 'K'.toInt), 'K'.toInt)
    val good = named
    drive(good, "city='Bern', unit='C')]<|tool_call_end|>")
    assert(good.closed)

  test("several calls are allowed in one block only when parallel calls are enabled"):
    val one = ConstrainedSampler.lfm2Moe(vocab, tools, None, multiple = false, required = true, inThought = true)
    drive(one, "clock()")
    assertNotEquals(prefer(one, ','.toInt), ','.toInt)
    val many = ConstrainedSampler.lfm2Moe(vocab, tools, None, multiple = true, required = true, inThought = true)
    drive(many, "clock(), weather(city='Bern')]<|tool_call_end|>")
    assertEquals(prefer(many, vocab.stops.head), vocab.stops.head)

  test("an answer held to a schema or a call block can follow a thought"):
    val answer = JsonGrammar.compile(ujson.read("""{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}""")).fold(fail(_), identity)
    val sampler = ConstrainedSampler.answerOrCall(vocab, template, answer, Map.empty, Map.empty, Map.empty,
      thinking = true, inThought = true, multiple = false, lfm = tools).get
    drive(sampler, "</think><|tool_call_start|>[weather(city='Bern')]<|tool_call_end|>")
    assert(sampler.closed)
    val saying = ConstrainedSampler.answerOrCall(vocab, template, answer, Map.empty, Map.empty, Map.empty,
      thinking = true, inThought = false, multiple = false, lfm = tools).get
    drive(saying, """{"text":"ok"}""")
    assert(saying.closed)

  test("the format is LFM2.5 and its names follow its rule"):
    assertEquals(StrictToolFormat.from(template), StrictToolFormat.Lfm2Moe)
    assert(Lfm2MoeToolGrammar.validName("weather_2"))
    assert(!Lfm2MoeToolGrammar.validName("bad name"))

  test("requests bind strict and required calls and an answer schema to the LFM2.5 grammar"):
    val controls = Seq("<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|tool_call_start|>", "<|tool_call_end|>")
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ')).map(_.toString)
    val tokenizer = MadeUpGguf.withFile(Seq(
      "general.architecture" -> MadeUpGguf.Meta.Str("lfm2moe"),
      "tokenizer.ggml.model" -> MadeUpGguf.Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> MadeUpGguf.Meta.Str("lfm2"),
      "tokenizer.ggml.tokens" -> MadeUpGguf.Meta.Strings(controls ++ letters),
      "tokenizer.ggml.token_type" -> MadeUpGguf.Meta.Ints(controls.map(_ => 3) ++ letters.map(_ => 1)),
      "tokenizer.ggml.bos_token_id" -> MadeUpGguf.Meta.Num(0),
      "tokenizer.ggml.eos_token_id" -> MadeUpGguf.Meta.Num(2),
    ), Nil)(Tokenizer.fromGguf)
    val encoder = PromptEncoder("lfm2.5", tokenizer, Some(template), None, None, false, 0)
    val vocabulary = GrammarVocabulary(tokenizer, encoder.stopTokens)
    val constraints = RequestConstraints(encoder, Some(template), StrictToolFormat.from(template), vocabulary)
    val params = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string", "enum" -> ujson.Arr("Bern"))),
      "required" -> ujson.Arr("city"), "additionalProperties" -> false)
    val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather", "strict" -> true, "parameters" -> params))
    def ask(choice: ujson.Value, format: Option[ujson.Value] = None, parallel: Option[Boolean] = None) =
      val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Where?")),
        "tools" -> ujson.Arr(tool), "tool_choice" -> choice, "think" -> true)
      format.foreach(f => body("response_format") = f)
      parallel.foreach(p => body("parallel_tool_calls") = p)
      RequestParser("lfm2.5", true, false, false, toolFormat = StrictToolFormat.Lfm2Moe,
        reasonsBeforeCall = encoder.reasonsBeforeCall, thinksUnasked = template.thinksUnasked,
        reasonsBeforeJson = template.reasonsBeforeJson).parse(body.render().getBytes(UTF_8), chat = true).ok.request
    def accepts(request: scallama.CompletionRequest, text: String, closed: Boolean = true): Unit =
      val sampler = encoder.afterReasoning(request, constraints.sampler(request).ok, vocabulary).get
      for id <- tokenizer.encode(text) do
        val logits = Array.fill(tokenizer.vocabSize)(-50f)
        logits(id) = 50f
        assertEquals(sampler.sample(logits, greedy), id, text)
      if closed then assert(sampler.closed, text)
      else
        val stop = tokenizer.eos
        val logits = Array.fill(tokenizer.vocabSize)(-50f)
        logits(stop) = 50f
        assertEquals(sampler.sample(logits, greedy), stop, text)
    val named = ask(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather")))
    assertEquals(named.lfmTools.keySet, Set("weather"))
    assert(named.constrainedNativeTools && !named.parallelToolCalls)
    accepts(named, "why</think><|tool_call_start|>[weather(city='Bern')]<|tool_call_end|>")
    val required = ask(ujson.Str("required"), parallel = Some(true))
    assertEquals(required.lfmTools.keySet, Set("weather"))
    assert(required.parallelToolCalls)
    accepts(required, "why</think><|tool_call_start|>[weather(city='Bern'), weather(city='Bern')]<|tool_call_end|>", closed = false)
    val schema = ujson.Obj("type" -> "json_schema", "json_schema" -> ujson.Obj("name" -> "place",
      "schema" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("city"))))
    val beside = ask(ujson.Str("auto"), format = Some(schema))
    assert(beside.constrainedNativeTools && beside.grammar.isDefined)
    val answering = encoder.afterReasoning(beside, constraints.sampler(beside).ok, vocabulary).get
    val text = """why</think>{"city":"Bern"}"""
    for id <- tokenizer.encode(text) do
      val logits = Array.fill(tokenizer.vocabSize)(-50f)
      logits(id) = 50f
      assertEquals(answering.sample(logits, greedy), id, text)
    assert(answering.closed)
    val bad = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather", "strict" -> true,
      "parameters" -> ujson.Obj("type" -> "string")))
    val refused = RequestParser("lfm2.5", true, false, false, toolFormat = StrictToolFormat.Lfm2Moe)
      .parse(ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Where?")),
        "tools" -> ujson.Arr(bad), "tool_choice" -> ujson.Str("auto")).render().getBytes(UTF_8), chat = true)
    assertEquals(refused.left.toOption.map(_.status), Some(400))

  test("a shorter name and a longer one select different schemas even with spaces before delimiters"):
    val number = ujson.read("""{"type":"object","properties":{"市":{"type":["integer","number"]}},"required":["市"],"additionalProperties":false}""")
    val choices = Map("f" -> tools("clock"), "ff" -> Lfm2MoeToolGrammar.compile(number).fold(fail(_), identity))
    val start = Lfm2MoeToolGrammar.required(choices, multiple = false)
    def accepts(call: String) = start.step((call + "]<|tool_call_end|>").getBytes(UTF_8)).exists(_.closed)
    assert(accepts("f()") && accepts("ff(市=1)") && accepts("ff (市 = 1.5)"))
    assert(!accepts("ff()") && !accepts("f (市=1)"))
