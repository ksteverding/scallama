package scallama.sampling

import scallama.StrictToolFormat
import scallama.tokenizer.ChatTemplate
import scallama.tokenizer.templates.Mistral
import java.nio.charset.StandardCharsets.UTF_8

class MistralToolGrammarSuite extends munit.FunSuite:
  private val nemo = ChatTemplate.select("nemochonk", _ == "[INST]").get
  private val schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("city"))
  private val answerSchema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("text" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("text"))
  private val grammar = JsonGrammar.compile(schema).fold(fail(_), identity)
  private val answerGrammar = JsonGrammar.compile(answerSchema).fold(fail(_), identity)
  private val tools = Map("get_weather" -> grammar)
  private val markers = Seq("[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]", "<EOS>")

  private final class Vocabulary extends GrammarVocabulary:
    private val markerTokens = markers
    val vocabSize = 256 + markerTokens.size
    private val stop = vocabSize - 1
    val stops = Set(stop)
    def bytes(id: Int): Array[Byte] =
      if id < 256 then Array(id.toByte) else markerTokens(id - 256).getBytes(UTF_8)
    def isSpecial(id: Int) = id >= 256
    def specialToken(s: String) = Option.when(markerTokens.contains(s))(256 + markerTokens.indexOf(s)).filter(isSpecial)
    def encode(text: String): List[Int] =
      if text.isEmpty then Nil
      else markers.filter(_.nonEmpty).find(text.startsWith) match
        case Some(marker) => specialToken(marker).get :: encode(text.drop(marker.length))
        case None         => String.valueOf(text.head).getBytes(UTF_8).toList.map(_ & 255) ::: encode(text.tail)

  private val vocab = Vocabulary()
  private val greedy = Sampler(SamplingParams.Greedy)
  private val wire = """[TOOL_CALLS]get_weather[ARGS]{"city":"Paris"}"""
  private val answer = """{"text":"Paris"}"""
  private val open = vocab.specialToken("[TOOL_CALLS]").get
  private val eos = vocab.stops.head

  private def prefer(sampler: ConstrainedSampler, id: Int): Int =
    val logits = Array.fill(vocab.vocabSize)(-50f)
    logits(id) = 50f
    sampler.sample(logits, greedy)

  private def drive(sampler: ConstrainedSampler, text: String, ordinary: Boolean = false): Unit =
    val ids = if ordinary then text.getBytes(UTF_8).toList.map(_ & 255) else vocab.encode(text)
    for id <- ids do assertEquals(prefer(sampler, id), id, clues(text, id))

  private def automatic(multiple: Boolean, structured: Boolean): ConstrainedSampler =
    if structured then ConstrainedSampler.answerOrCall(vocab, nemo, answerGrammar, tools, Map.empty, Map.empty,
      thinking = true, inThought = false, multiple = multiple).get
    else ConstrainedSampler.automatic(vocab, nemo, tools, thinking = true, multiple = multiple).get

  test("strict arguments start after the pre-filled opening brace, and a schema is enforced") {
    val sampler = ConstrainedSampler(vocab, grammar, objectOpened = true)
    drive(sampler, """"city":"Paris"}""")
    assert(sampler.closed)
    val bad = ConstrainedSampler(vocab, grammar, objectOpened = true)
    drive(bad, """"city":""")
    val logits = Array.fill(vocab.vocabSize)(-50f)
    val refused = '1'.toInt
    logits(refused) = 50f
    assert(!bad.closed)
    assertNotEquals(bad.sample(logits, greedy), refused)
    assert(!bad.closed)
  }

  for (name, template) <- Seq("NemoChonk" -> nemo, "Mistral V7" -> Mistral(Mistral.Generation.V7)) do
    test(s"For $name, a required call starts with the call marker and the offered name, and refuses an answer") {
      val sampler = ConstrainedSampler.automatic(vocab, template, tools, thinking = false, multiple = false, required = true).get
      drive(sampler, wire.stripPrefix("[TOOL_CALLS]"))
      assert(sampler.closed)
      val stopLogits = Array.fill(vocab.vocabSize)(-50f)
      stopLogits(vocab.stops.head) = 50f
      assertEquals(sampler.sample(stopLogits, greedy), vocab.stops.head)
      val fresh = ConstrainedSampler.automatic(vocab, template, tools, thinking = false, multiple = false, required = true).get
      val logits = Array.fill(vocab.vocabSize)(-50f)
      logits(vocab.encode("hello").head) = 50f
      assert(fresh.sample(logits, greedy) != vocab.encode("hello").head)
    }

    test(s"For $name, an automatic call allows an answer or a call, and several calls only when asked") {
      val one = ConstrainedSampler.automatic(vocab, template, tools, thinking = false, multiple = false, required = false).get
      drive(one, answer)
      assert(!one.closed)
      val call = ConstrainedSampler.automatic(vocab, template, tools, thinking = false, multiple = false, required = false).get
      drive(call, wire)
      assert(call.closed)
      val two = ConstrainedSampler.automatic(vocab, template, tools, thinking = false, multiple = true, required = false).get
      drive(two, wire + "\n" + wire)
      assert(!two.closed)
      val empty = ConstrainedSampler.automatic(vocab, template, tools, thinking = false, multiple = false, required = false).get
      assertEquals(prefer(empty, eos), eos)
    }

    test(s"For $name, an answer or a call is held to the offered schema and names") {
      val sampler = ConstrainedSampler.answerOrCall(vocab, template, answerGrammar, tools, Map.empty, Map.empty,
        thinking = false, inThought = false, multiple = false).get
      drive(sampler, answer)
      assert(sampler.closed)
      val calling = ConstrainedSampler.answerOrCall(vocab, template, answerGrammar, tools, Map.empty, Map.empty,
        thinking = false, inThought = false, multiple = false).get
      drive(calling, wire)
      assert(calling.closed)
    }

    test(s"For $name, an answer held to a schema beside tools can hold the marker token [ARGS] in a string") {
      val sampler = ConstrainedSampler.answerOrCall(vocab, template, answerGrammar, tools, Map.empty, Map.empty,
        thinking = false, inThought = false, multiple = false).get
      val text = """{"text":"[ARGS]"}"""
      assert(vocab.encode(text).contains(vocab.specialToken("[ARGS]").get))
      drive(sampler, text)
      assert(sampler.closed)
    }

    test(s"For $name, a strict named tool has its strict format and is prefilled after the opening") {
      val (format, brace) = if template == nemo then (StrictToolFormat.Mistral, "{") else (StrictToolFormat.MistralCall, "")
      assertEquals(StrictToolFormat.from(template), format)
      assertEquals(StrictToolFormat.from(template).constrains, true)
      assert(template.toolSyntax.get.opening(Some("get_weather")) == "[TOOL_CALLS]get_weather[ARGS]" + brace)
      assertEquals(StrictToolFormat.from(template).allowsParallel, true)
    }

  test("NemoChonk can discuss a call in a thought, but a real call must use an offered name and schema") {
    val sampler = ConstrainedSampler.automatic(vocab, nemo, tools, thinking = true).get
    drive(sampler, "[THINK]Use [TOOL_CALLS]?[/THINK][TOOL_CALLS]")
    def refuses(char: Char): Unit =
      val logits = Array.fill(vocab.vocabSize)(-50f)
      logits(char.toInt) = 50f
      assertNotEquals(sampler.sample(logits, greedy), char.toInt)
    refuses('x')
    val fresh = ConstrainedSampler.automatic(vocab, nemo, tools, thinking = true).get
    drive(fresh, """[THINK]Yes[/THINK][TOOL_CALLS]get_weather[ARGS]{"city":""")
    val logits = Array.fill(vocab.vocabSize)(-50f)
    logits('1'.toInt) = 50f
    assertNotEquals(fresh.sample(logits, greedy), '1'.toInt)
  }

  test("a schema allows a thought before the answer or call but keeps its delimiters out of JSON strings") {
    def fresh = ConstrainedSampler.answerOrCall(vocab, nemo, answerGrammar, tools, Map.empty, Map.empty,
      thinking = true, inThought = false, multiple = false).get
    for suffix <- Seq(answer, wire) do
      val held = fresh
      drive(held, "[THINK]Test[/THINK]" + suffix)
      assert(held.closed)
    val held = fresh
    drive(held, """{"text":"[THINK""")
    val logits = Array.fill(vocab.vocabSize)(-50f)
    logits(']'.toInt) = 50f
    assertNotEquals(held.sample(logits, greedy), ']'.toInt)
  }

  test("only the sampled call token opens a strict call, including the second of a pair") {
    for multiple <- Seq(false, true) do
      val held = ConstrainedSampler.automatic(vocab, nemo, tools, thinking = true, multiple = multiple).get
      drive(held, "[TOOL_CALLS]", ordinary = true)
      drive(held, " is the marker. " + wire)
      if multiple then assertNotEquals(prefer(held, '['.toInt), '['.toInt)
  }

  test("a sampled call inside an ordinary imitation of a call still needs its own city") {
    val held = automatic(multiple = false, structured = false)
    drive(held, """[TOOL_CALLS]get_weather[ARGS]{"city":"""", ordinary = true)
    drive(held, "[TOOL_CALLS]get_weather[ARGS]")
    assertNotEquals(prefer(held, '}'.toInt), '}'.toInt)
  }

  test("a thought and a string argument can both quote the sampled opener") {
    for ordinary <- Seq(false, true) do
      val held = automatic(multiple = false, structured = false)
      drive(held, "[THINK]", ordinary)
      drive(held, "[TOOL_CALLS]example")
      drive(held, "[/THINK]", ordinary)
      drive(held, "[TOOL_CALLS]get_weather")
      drive(held, "[ARGS]", ordinary)
      drive(held, """{"city":"[THINK][TOOL_CALLS][ARGS][/THINK]"}""")
      assert(held.closed)
  }

  test("an answer string may spell the opener with ordinary IDs but cannot sample the opener") {
    def string =
      val held = automatic(multiple = false, structured = true)
      drive(held, """{"text":"""")
      held
    val literal = string
    drive(literal, "[TOOL_CALLS]", ordinary = true)
    drive(literal, """[ARGS]"}""")
    assert(literal.closed)
    assertNotEquals(prefer(string, open), open)
  }

  test("the first and second automatic calls both enforce the argument type and forbid early EOS") {
    for structured <- Seq(false, true); before <- Seq("", wire + "\n") do
      def at(prefix: String) =
        val held = automatic(multiple = true, structured = structured)
        drive(held, before + "[TOOL_CALLS]" + prefix)
        held
      val value = """get_weather[ARGS]{"city":"""
      assertNotEquals(prefer(at(""), eos), eos)
      assertNotEquals(prefer(at(value), eos), eos)
      assertNotEquals(prefer(at(value), '7'.toInt), '7'.toInt)
      val done = at(wire.stripPrefix("[TOOL_CALLS]"))
      assert(!done.closed)
      assertEquals(prefer(done, eos), eos)
  }

  test("after a strict call only a parallel turn admits another sampled opener") {
    for structured <- Seq(false, true); multiple <- Seq(false, true) do
      def after =
        val held = automatic(multiple, structured)
        drive(held, wire)
        assertEquals(held.closed, !multiple)
        held
      assertEquals(prefer(after, open) == open, multiple)
      for id <- Seq('['.toInt, 'x'.toInt, vocab.specialToken("[THINK]").get, vocab.specialToken("[ARGS]").get) do
        assertNotEquals(prefer(after, id), id)
  }

  test("even a schema that allows any value must start a tool argument object") {
    val any = JsonGrammar.compile(ujson.Obj()).fold(fail(_), identity)
    val held = ConstrainedSampler.automatic(vocab, nemo, Map("f" -> any), thinking = false).get
    drive(held, "[TOOL_CALLS]f[ARGS] ")
    val logits = Array.fill(vocab.vocabSize)(-50f)
    logits('n'.toInt) = 50f
    assertNotEquals(held.sample(logits, greedy), 'n'.toInt)
  }
