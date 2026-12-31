package scallama.sampling

import scallama.tokenizer.{ChatTemplate, ResponseEvent, ResponseReader, SampledText, SpecialToken, Utf8Assembler}
import scallama.tokenizer.templates.{Qwen3Coder, Qwen35}
import java.nio.charset.StandardCharsets.UTF_8

class AnswerOrCallSuite extends munit.FunSuite:
  private val markers = Seq("<tool_call>", "</tool_call>", "<think>", "</think>", "<|tool_call>", "<tool_call|>", "<|channel>", "<channel|>", "<|\"|>")

  /** Every byte is a token, and so is every marker. */
  private class Vocabulary(marked: Seq[String] = markers) extends GrammarVocabulary:
    val vocabSize = 256 + marked.size + 1
    val stop = vocabSize - 1
    val stops = Set(stop)
    def bytes(id: Int) = if id < 256 then Array(id.toByte) else if id == stop then "<EOS>".getBytes(UTF_8) else marked(id - 256).getBytes(UTF_8)
    def isSpecial(id: Int) = id >= 256
    def specialToken(s: String) = Option(marked.indexOf(s)).filter(_ >= 0).map(_ + 256)
    def controls = marked.indices.map(i => (i + 256) -> marked(i)).toMap
    /** The text with its markers as tokens, or as ordinary bytes. */
    def encode(text: String, marks: Boolean = true): List[Int] =
      if text.isEmpty then Nil
      else marked.find(m => marks && text.startsWith(m)) match
        case Some(m) => specialToken(m).get :: encode(text.drop(m.length), marks)
        case None    => text.take(1).getBytes(UTF_8).toList.map(_ & 255) ::: encode(text.drop(1), marks)

  private val vocab = Vocabulary()
  private val answer = JsonGrammar.compile(ujson.read(
    """{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}""")).fold(fail(_), identity)
  private val parameters = ujson.read("""{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}""")
  private val offered = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "find", "strict" -> true, "parameters" -> parameters)))

  private case class Family(name: String, template: ChatTemplate, call: String, think: String, close: String)
  private val coderCall = "<tool_call>\n<function=find>\n<parameter=city>\nBern\n</parameter>\n</function>\n</tool_call>"
  private val families = Seq(
    Family("Qwen3", ChatTemplate.Qwen3, "<tool_call>\n{\"name\": \"find\", \"arguments\": {\"city\":\"Bern\"}}\n</tool_call>", "<think>", "</think>"),
    Family("Qwen3.5", Qwen35, coderCall, "<think>", "</think>"),
    Family("Coder", Qwen3Coder(""), coderCall, "<think>", "</think>"),
    Family("Granite", ChatTemplate.Granite4, coderCall, "<think>", "</think>"),
    Family("Gemma", ChatTemplate.Gemma4, "<|tool_call>call:find{city:<|\"|>Bern<|\"|>}<tool_call|>", "<|channel>thought\n", "<channel|>"),
  )

  private def sampler(f: Family, thinking: Boolean = false, inThought: Boolean = false, multiple: Boolean = false, vocab: Vocabulary = vocab) =
    val json = if f.name == "Qwen3" then Map("find" -> JsonGrammar.compile(parameters).toOption.get) else Map.empty
    val coder = if f.call == coderCall then Map("find" -> CoderToolGrammar.compile(parameters).toOption.get) else Map.empty
    val gemma = if f.name == "Gemma" then Map("find" -> GemmaToolGrammar.compile(parameters).toOption.get) else Map.empty
    ConstrainedSampler.answerOrCall(vocab, f.template, answer, json, coder, gemma, thinking, inThought, multiple)

  private val greedy = Sampler(SamplingParams.Greedy)
  private def takes(s: ConstrainedSampler, id: Int): Boolean =
    val logits = Array.fill(vocab.vocabSize)(-50f)
    logits(id) = 50f
    s.sample(logits, greedy) == id
  private def takesAll(s: ConstrainedSampler, ids: List[Int]): Boolean = ids.forall(takes(s, _))
  private def refusesAfter(f: Family, before: List[Int], id: Int, thinking: Boolean = false): Unit =
    val s = sampler(f, thinking).get
    assert(takesAll(s, before), clues(f.name, before))
    assert(!takes(s, id), clues(f.name, String(vocab.bytes(id), UTF_8)))

  private def responseReader(f: Family, opening: String = "", repeated: Boolean = false): ResponseReader =
    val plain = ResponseReader(f.template, false, offered, SampledText(opening), controls = vocab.controls)
    if repeated then plain.parallel else plain.automatic

  private def read(f: Family, ids: List[Int], opening: String = "", repeated: Boolean = false): Seq[ResponseEvent] =
    val reader = responseReader(f, opening, repeated)
    val utf8 = Utf8Assembler()
    ids.flatMap { id =>
      val text = utf8.feed(vocab.bytes(id))
      reader.feed(SampledText(text, if vocab.isSpecial(id) then Vector(SpecialToken(id, 0, text.length)) else Vector.empty))
    } ++ reader.finish()

  /** Each token's text arrives one character at a time, with its special span. */
  private def readStreamed(f: Family, ids: List[Int]): Seq[ResponseEvent] =
    val reader = responseReader(f)
    val utf8 = Utf8Assembler()
    ids.flatMap { id =>
      val text = utf8.feed(vocab.bytes(id))
      val chunk = SampledText(text, if vocab.isSpecial(id) then Vector(SpecialToken(id, 0, text.length)) else Vector.empty)
      chunk.text.indices.flatMap(i => reader.feed(chunk.slice(i, i + 1)))
    } ++ reader.finish()

  /** The whole answer arrives in one chunk. */
  private def readWhole(f: Family, ids: List[Int]): Seq[ResponseEvent] =
    val reader = responseReader(f)
    val utf8 = Utf8Assembler()
    val text = new StringBuilder
    val specials = Vector.newBuilder[SpecialToken]
    ids.foreach { id =>
      val piece = utf8.feed(vocab.bytes(id))
      val from = text.length
      text ++= piece
      if vocab.isSpecial(id) then specials += SpecialToken(id, from, text.length)
    }
    reader.feed(SampledText(text.result(), specials.result())) ++ reader.finish()
  private def content(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.Content(s) => s }.mkString
  private def reasoning(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString
  private def calls(pieces: Seq[ResponseEvent]) = pieces.collect { case ResponseEvent.CallStart(s) => s }

  for marker <- Seq("<think>", "<tool_call>") do
    test(s"an unfinished thought marker cannot be followed by a fresh $marker token") {
      val family = families.head
      for prefix <- Seq("<", "<thi") do
        val start = vocab.encode(prefix, marks = false)
        refusesAfter(family, start, vocab.specialToken(marker).get, thinking = true)
        val ids = start ++ vocab.encode("<think>".drop(prefix.length) + """x</think>{"text":"ok"}""")
        val s = sampler(family, thinking = true).get
        assert(takesAll(s, ids) && s.closed)
        for pieces <- Seq(readWhole(family, ids), readStreamed(family, ids)) do
          assertEquals(content(pieces), """{"text":"ok"}""")
          assertEquals(reasoning(pieces), "x")
    }

  test("Coder: no thought comes first, since its reader would leave the thought in the answer") {
    val coder = families.find(_.name == "Coder").get
    refusesAfter(coder, Nil, vocab.specialToken("<think>").get, thinking = true)
    val s = sampler(coder, thinking = true).get
    val ids = vocab.encode("""{"text":"x"}""")
    assert(takesAll(s, ids) && s.closed)
    assertEquals(content(read(coder, ids)), """{"text":"x"}""")
  }

  test("Coder: an answer can hold the tags of a thought, since its reader leaves them there") {
    val coder = families.find(_.name == "Coder").get
    val text = """{"text":"<think> opens and </think> closes"}"""
    for marks <- Seq(false, true) do
      val s = sampler(coder).get
      val ids = vocab.encode(text, marks)
      assert(takesAll(s, ids) && s.closed, marks)
      assertEquals(content(read(coder, ids)), text)
  }

  for f <- families do
    test(s"${f.name}: a turn is a call opened by its token, or an answer held to the schema") {
      val said = sampler(f).get
      val text = """{"text":"a <tool_call> or <|tool_call> in 雪 & <b>"}"""
      val ids = vocab.encode(text, marks = false)
      assert(takesAll(said, ids) && said.closed)
      assertEquals(read(f, ids).collect { case ResponseEvent.Content(s) => s; case other => fail(other.toString) }.mkString, text)
      val calling = sampler(f).get
      assert(takesAll(calling, vocab.encode(f.call)) && calling.closed)
      val pieces = read(f, vocab.encode(f.call))
      assertEquals(calls(pieces), Seq("find"))
      assertEquals(ujson.read(pieces.collect { case ResponseEvent.Arguments(s) => s }.mkString), ujson.Obj("city" -> "Bern"))
      assertEquals(content(pieces), "")
    }

    test(s"${f.name}: prose, a spelled marker, an early end and a marker inside the answer are masked") {
      val open = vocab.encode(f.call).head
      for id <- Seq('<'.toInt, 'I'.toInt, vocab.stop, vocab.specialToken(f.think.stripSuffix("thought\n")).get) do refusesAfter(f, Nil, id)
      val inside = vocab.encode("{\"text\":\"")
      for id <- Seq(open, vocab.stop) do refusesAfter(f, inside, id)
      refusesAfter(f, vocab.encode(f.call).dropRight(1), vocab.stop)
    }

    if f.name != "Coder" then test(s"${f.name}: the marker that closes a thought is escaped in an answer") {
      // The reader takes it for one wherever it is spelled; escaped it is text.
      refusesAfter(f, vocab.encode("{\"text\":\"") ::: vocab.encode(f.close.dropRight(1), marks = false), '>')
      refusesAfter(f, vocab.encode("{\"text\":\""), vocab.specialToken(f.close).get)
      val escaped = "{\"text\":\"" + f.close.dropRight(1) + "\\u003e\"}"
      val s = sampler(f).get
      assert(takesAll(s, vocab.encode(escaped, marks = false)) && s.closed)
      assertEquals(content(read(f, vocab.encode(escaped, marks = false))), escaped)
    }

    if f.name != "Coder" then test(s"${f.name}: a thought may come first where thinking is on") {
      val thought = "plan <b> " + f.close.take(4) + " done" + f.close + "\n\n"
      for (thinking, inThought, prefix) <- Seq((true, false, f.think + thought), (true, true, thought)); body <- Seq("""{"text":"x"}""", f.call) do
        val s = sampler(f, thinking, inThought).get
        val ids = vocab.encode(prefix + body)
        assert(takesAll(s, ids) && s.closed, clues(prefix, body))
        if !inThought then
          val pieces = read(f, ids)
          assertEquals(reasoning(pieces).trim, thought.stripSuffix(f.close + "\n\n"))
          if body == f.call then assertEquals(calls(pieces), Seq("find")) else assertEquals(content(pieces), body)
      refusesAfter(f, vocab.encode(f.think + "plan"), vocab.stop, thinking = true)
      refusesAfter(f, vocab.encode(f.think + "plan" + f.close), 'I', thinking = true)
    }

    test(s"${f.name}: calls repeat only when asked for, and nothing follows an answer") {
      val twice = f.call + "\n" + f.call
      val several = sampler(f, multiple = true).get
      assert(takesAll(several, vocab.encode(twice)) && takes(several, vocab.stop))
      assertEquals(calls(read(f, vocab.encode(twice), repeated = true)), Seq("find", "find"))
      val s = sampler(f, multiple = true).get
      assert(takesAll(s, vocab.encode("""{"text":"x"}""")) && s.closed)
      val one = sampler(f).get
      val call = vocab.encode(f.call)
      assert(takesAll(one, call) && one.closed)
      assert(!takes(one, call.head), clues(f.name))
    }

    test(s"${f.name}: a vocabulary without a token for the call marker cannot tell the two apart") {
      assertEquals(sampler(f, vocab = Vocabulary(Seq("<think>", "</think>"))), None)
    }

    test(s"${f.name}: a leading line break precedes a call or an answer, whole and streamed in single bytes") {
      val callIds = vocab.encode("\n" + f.call)
      val calling = sampler(f).get
      assert(takesAll(calling, callIds) && calling.closed)
      for pieces <- Seq(read(f, callIds), readStreamed(f, callIds), readWhole(f, callIds)) do
        assertEquals(calls(pieces), Seq("find"))
        assertEquals(ujson.read(pieces.collect { case ResponseEvent.Arguments(s) => s }.mkString), ujson.Obj("city" -> "Bern"))
        assertEquals(content(pieces), "")
      val text = """{"text":"x"}"""
      val answerIds = vocab.encode("\n" + text)
      val saying = sampler(f).get
      assert(takesAll(saying, answerIds) && saying.closed)
      for pieces <- Seq(read(f, answerIds), readStreamed(f, answerIds), readWhole(f, answerIds)) do
        assertEquals(content(pieces), text)
        assertEquals(ujson.read(content(pieces)), ujson.Obj("text" -> "x"))
    }

    test(s"${f.name}: leading white space is bounded before a call or an answer") {
      for lead <- Seq(" ", "\t", "\n", "\r\n", "\n\n", " " * 8, "\n" + " " * 8) do
        val calling = sampler(f).get
        assert(takesAll(calling, vocab.encode(lead + f.call)) && calling.closed, clues(f.name, lead))
        val saying = sampler(f).get
        assert(takesAll(saying, vocab.encode(lead + """{"text":"x"}""")) && saying.closed, clues(f.name, lead))
      for (before, next) <- Seq(("\n\n", '\n'), (" " * 8, ' '), ("\n" + " " * 8, ' '), ("\t" * 8, '\t'), ("\r" * 8, '\r')) do
        refusesAfter(f, vocab.encode(before), next.toInt)
      if f.name != "Coder" then
        refusesAfter(f, vocab.encode(f.think + "plan" + f.close + "\n\n"), '\n', thinking = true)
      // A model that keeps choosing white space must pick a legal start once the bound is spent.
      val s = sampler(f).get
      assert(takesAll(s, vocab.encode("\n\n" + " " * 8)))
      val logits = Array.fill(vocab.vocabSize)(-50f)
      Seq(' ', '\t', '\n', '\r').foreach(c => vocab.encode(c.toString).foreach(id => logits(id) = 50f))
      val chosen = s.sample(logits, greedy)
      assert(!Seq(' ', '\t', '\n', '\r').map(_.toInt).contains(chosen), clues(f.name, chosen))
      assert(chosen != vocab.stop, clues(f.name, chosen))
    }
