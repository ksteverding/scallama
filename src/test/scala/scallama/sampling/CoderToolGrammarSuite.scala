package scallama.sampling

import scallama.tokenizer.{ResponseEvent, ResponseReader, SampledText, ToolCall, Utf8Assembler}
import scallama.tokenizer.templates.{Qwen3Coder, Qwen3CoderXml}
import java.nio.charset.StandardCharsets.UTF_8

class CoderToolGrammarSuite extends munit.FunSuite:
  private val template = Qwen3Coder("<function=fn> <parameter=arg>")
  private def bytes(s: String) = s.getBytes(UTF_8)
  private def kind(name: String) = ujson.Obj("type" -> name)
  private def record(required: Seq[String], fields: (String, ujson.Value)*) =
    ujson.Obj("type" -> "object", "properties" -> ujson.Obj.from(fields),
      "required" -> ujson.Arr.from(required.map(ujson.Str(_))), "additionalProperties" -> false)
  private def compile(s: ujson.Value) = CoderToolGrammar.compile(s).fold(fail(_), identity)
  private def parameter(key: String, body: String) = s"<parameter=$key>\n$body\n</parameter>\n"
  private def call(name: String, body: String = "") = Qwen3CoderXml.opening(Some(name)) + body + "</function>\n</tool_call>"
  private val schemas = Map("find" -> record(Seq("city"), "city" -> kind("string")),
    "finder" -> record(Seq("id"), "id" -> kind("integer")), "ping" -> record(Nil))
  private def offered(specs: Map[String, ujson.Value], loose: Set[String]) = specs.toVector.map { (name, schema) =>
    ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "parameters" -> schema, "strict" -> !loose(name)))
  }
  private val choices = schemas.map((name, s) => name -> compile(s))
  private def start(forced: Option[String] = None) =
    CoderToolGrammar.start(forced.fold(choices)(name => Map(name -> choices(name))), forced)

  private def splits(text: String): Seq[Seq[Array[Byte]]] =
    val all = bytes(text)
    (0 to all.length).map(i => Seq(all.take(i), all.drop(i))) :+ all.iterator.map(b => Array(b)).toVector

  private def step(state: OutputState, parts: Seq[Array[Byte]]) =
    parts.foldLeft(Option(state))((at, chunk) => at.flatMap(_.step(chunk)))

  private def read(specs: Map[String, ujson.Value], parts: Seq[Array[Byte]], opening: String = "", stream: Boolean = false,
                   loose: Set[String] = Set.empty): Seq[ResponseEvent] =
    val native = ResponseReader(template, false, offered(specs, loose), SampledText(opening))
    val reader = if stream then native.automatic else native
    val utf8 = Utf8Assembler()
    parts.flatMap(b => reader.feed(utf8.feed(b))) ++ reader.feed(utf8.flush()) ++ reader.finish()

  test("shared-prefix names select their own schema; the named prefill starts inside that function") {
    val city = call("find", parameter("city", "001雪😺"))
    for (name, wire, args) <- Seq(("find", city, ujson.Obj("city" -> "001雪😺")),
        ("finder", call("finder", parameter("id", "-17")), ujson.Obj("id" -> -17)), ("ping", call("ping"), ujson.Obj()));
        forced <- Seq(None, Some(name)) do
      val opening = forced.fold("")(n => Qwen3CoderXml.opening(Some(n)))
      val state = start(forced)
      for chunks <- splits(wire.stripPrefix(opening)) do
        assert(step(state, chunks).exists(s => s.closed && s.canStop), clues(name, forced, chunks.head.length))
        assertEquals(read(schemas, chunks, opening), Seq(ResponseEvent.Calls(Seq(ToolCall(name, args)))))
        val events = read(schemas, chunks, opening, stream = true)
        assertEquals(events.collect { case ResponseEvent.CallStart(n) => n }, Seq(name))
        assertEquals(events.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true))
        assertEquals(ujson.read(events.collect { case ResponseEvent.Arguments(s) => s }.mkString), args: ujson.Value)
    for bad <- Seq(city.replace("function=find>", "function=finder>"), city.replace("function=find>", "function=fin>"),
        call("finder", parameter("id", "12.5")), city + call("ping"), city + " trailing") do
      assertEquals(start().step(bytes(bad)), None, bad)
    assertEquals(start(Some("find")).step(bytes(call("finder"))), None)
  }

  test("Coder prose, cancelled tag prefixes and the orphan opener agree with both readers at EOS") {
    val plain = "<think>雪</think> It says <tool_calX and <tool_ca"
    val answer = "Paris is 4837.\n"
    val opener = answer + "<tool_call>"
    val emSpace = "\u2003"
    for (wire, expected) <- Seq(plain -> plain, " \n\t" -> "", (opener + "\n") -> answer, (opener + emSpace) -> answer);
        parts <- splits(wire) do
      assert(step(start(), parts).exists(s => s.canStop && !s.closed), wire)
      for stream <- Seq(false, true) do
        val pieces = read(schemas, parts, stream = stream)
        assert(pieces.forall { case ResponseEvent.Content(_) => true; case _ => false }, clues(wire, pieces))
        assertEquals(pieces.collect { case ResponseEvent.Content(s) => s }.mkString, expected)
    for unfinished <- Seq("<tool_call>", " \n<tool_call>\n", answer + "<tool_call>\n<function=") do
      assert(start().step(bytes(unfinished)).exists(s => !s.closed && !s.canStop), unfinished)
    for n <- 1 until bytes(emSpace).length do
      assert(step(start(), Seq(bytes(opener), bytes(emSpace).take(n))).exists(s => !s.canStop && !s.closed), n.toString)
    assertEquals(start().step(bytes(opener + emSpace + "<function=")), None)
    val afterProse = plain + call("ping")
    assert(start().step(bytes(afterProse)).exists(_.closed))
    assertEquals(read(schemas, Seq(bytes(afterProse))).collect { case ResponseEvent.Calls(cs) => cs }.flatten, Seq(ToolCall("ping", ujson.Obj())))
  }

  test("ordered optional fields and nested JSON preserve reader types and escaped markup") {
    val row = record(Seq("label"), "label" -> kind("string"), "live" -> kind("boolean"))
    val spec = record(Seq("rows", "none"), "before" -> kind("integer"), "rows" -> ujson.Obj("type" -> "array", "items" -> row),
      "none" -> kind("null"), "after" -> kind("string"))
    val state = CoderToolGrammar.start(Map("save" -> compile(spec)), None)
    val nested = """[{"label":"</parameter>雪","live":false},{"label":"two"}]""".replace("<", "\\u003c")
    val core = parameter("rows", nested) + parameter("none", "null")
    for (body, args) <- Seq(core -> ujson.Obj("rows" -> ujson.read(nested), "none" -> ujson.Null),
        (parameter("before", "-2") + core + parameter("after", "001")) ->
          ujson.Obj("before" -> -2, "rows" -> ujson.read(nested), "none" -> ujson.Null, "after" -> "001")) do
      val wire = call("save", body)
      val chunks = bytes(wire).grouped(1).toVector
      assert(step(state, chunks).exists(_.closed), wire)
      val events = read(Map("save" -> spec), chunks, stream = true)
      assertEquals(events.last, ResponseEvent.CallEnd(true))
      assertEquals(ujson.read(events.collect { case ResponseEvent.Arguments(s) => s }.mkString), args: ujson.Value)
    for bad <- Seq("", parameter("none", "null"), core + parameter("before", "2"), core + parameter("none", "null"),
        core.replace("false", "2"), core.replace("label", "other"), core.replace("\\u003c", "<"),
        parameter("before", "0\n</parameter>\n<parameter=alien>\n0") + core) do
      assertEquals(state.step(bytes(call("save", bad))), None, bad)
  }

  test("every length cut after a named call starts leaves the grammar and both readers incomplete") {
    val wire = call("find", parameter("city", "Zürich 😺"))
    val opening = Qwen3CoderXml.opening(Some("find"))
    val suffix = bytes(wire.stripPrefix(opening))
    for end <- 0 until suffix.length do
      val parts = Seq(suffix.take(end))
      assert(step(start(Some("find")), parts).exists(s => !s.closed && !s.canStop), end.toString)
      assert(!read(schemas, parts, opening).exists { case ResponseEvent.Calls(_) => true; case _ => false })
      val events = read(schemas, parts, opening, stream = true)
      assertEquals(events.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(false), end.toString)
  }

  test("strict compilation refuses unsupported types, unrepresentable XML values and excessive nesting") {
    def wrapped(field: ujson.Value) = record(Seq("value"), "value" -> field)
    val deep = (1 to 66).foldLeft[ujson.Value](kind("string"))((inside, _) => ujson.Obj("type" -> "array", "items" -> inside))
    for bad <- Seq(kind("integer"), wrapped(ujson.Obj("type" -> "integer", "multipleOf" -> 2)), wrapped(deep),
        // Between the tags a string has no quotes: 9 would be read as the integer that the bound forbids.
        wrapped(ujson.Obj("type" -> ujson.Arr("string", "integer"), "maximum" -> 5)), wrapped(ujson.Obj("enum" -> ujson.Arr("1", 2))),
        wrapped(ujson.Obj("anyOf" -> ujson.Arr(kind("string"), ujson.Obj("type" -> "array", "items" -> kind("null"))))),
        wrapped(ujson.Obj("enum" -> ujson.Arr("first</parameter>last"))),
        record(Seq("x>"), "x>" -> kind("string"))) do
      assert(CoderToolGrammar.compile(bad).isLeft, bad.render())
    assert(CoderToolGrammar.validName("find-2"))
    assert(CoderToolGrammar.validName("😺" * 64))
    for name <- Seq("", "look>up", "f\n<function=other", " find ", "😺" * 65) do assert(!CoderToolGrammar.validName(name), name)
  }

  test("strict parameters with unions, constants, references and bounds are read back as the type the schema allows") {
    val spec = ujson.read("""{"type":"object","required":["a","b","c","d","e"],"properties":{
      "a":{"anyOf":[{"type":"string"},{"type":"null"}]},"b":{"type":["integer","null"],"maximum":5},"c":{"$ref":"#/$defs/level"},
      "d":{"const":true},"e":{"type":["string","integer"]},"f":{"$ref":"#/$defs/at"}},
      "$defs":{"level":{"enum":[1,2.5]},"at":{"type":"object","properties":{"lat":{"type":"number"}},"required":["lat"]}}}""")
    val state = CoderToolGrammar.start(Map("save" -> compile(spec)), None)
    def fields(vs: String*) = Seq("a", "b", "c", "d", "e", "f").zip(vs).map(parameter(_, _)).mkString
    for (body, args) <- Seq(
        fields("null", "None", "2.5", "true", "12", """{"lat":-1.5e1}""") -> """{"a":null,"b":null,"c":2.5,"d":true,"e":12,"f":{"lat":-15}}""",
        fields("nullable", "-3", "1", "true", "twelve") -> """{"a":"nullable","b":-3,"c":1,"d":true,"e":"twelve"}""") do
      val chunks = bytes(call("save", body)).grouped(1).toVector
      assert(step(state, chunks).exists(_.closed), body)
      val events = read(Map("save" -> spec), chunks, stream = true)
      assertEquals(events.last, ResponseEvent.CallEnd(true))
      assertEquals(ujson.read(events.collect { case ResponseEvent.Arguments(s) => s }.mkString), ujson.read(args))
    for bad <- Seq(fields("x", "6", "1", "true", "y"), fields("x", "1", "2", "true", "y"), fields("x", "1", "1", "false", "y"),
        fields("x", "1", "1", "true", "y", "{}")) do
      assertEquals(state.step(bytes(call("save", bad))), None, bad)
  }

  test("strict dictionary parameters accept zero, one and two entries of their value type") {
    val spec = ujson.Obj("type" -> "object", "additionalProperties" -> kind("integer"))
    for granite <- Seq(false, true) do
      val state = CoderToolGrammar.start(Map("save" -> compile(spec)), None, granite = granite)
      for (body, args) <- Seq("" -> ujson.Obj(), parameter("one", "1") -> ujson.Obj("one" -> 1),
          parameter("one", "1") + parameter("two", "-2") -> ujson.Obj("one" -> 1, "two" -> -2)) do
        val wire = call("save", body)
        for chunks <- splits(wire) :+ bytes(wire).grouped(1).toVector do
          assert(step(state, chunks).exists(_.closed), clues(granite, body))
          assertEquals(read(Map("save" -> spec), chunks), Seq(ResponseEvent.Calls(Seq(ToolCall("save", args)))))
      for bad <- Seq(parameter("one", "1.5"), parameter("one", "\"1\""), parameter("one", "null"), parameter("one", "x")) do
        assertEquals(state.step(bytes(call("save", bad))), None, clues(granite, bad))
  }

  test("loose selections use the declared wire types for nullable, number and raw string fields") {
    val spec = record(Nil, "maybe" -> ujson.Obj("type" -> ujson.Arr("string", "null")), "size" -> kind("number"), "text" -> kind("string"))
    val mixed = choices.updated("ordinary", CoderToolGrammar.loose(spec))
    val state = CoderToolGrammar.start(mixed, None)
    for (value, expected) <- Seq("null" -> ujson.Null, "001" -> ujson.Str("001"), "雪😺" -> ujson.Str("雪😺")) do
      val wire = call("ordinary", parameter("maybe", value) + parameter("size", "-1.25e2") + parameter("text", "null"))
      val parts = bytes(wire).grouped(1).toVector
      assert(step(state, parts).exists(_.closed), wire)
      val args = ujson.Obj("maybe" -> expected, "size" -> -125, "text" -> "null")
      val events = read(schemas.updated("ordinary", spec), parts, stream = true, loose = Set("ordinary"))
      assertEquals(events.last, ResponseEvent.CallEnd(true))
      assertEquals(ujson.read(events.collect { case ResponseEvent.Arguments(s) => s }.mkString), args: ujson.Value)
    assert(state.step(bytes(call("ordinary"))).exists(_.closed))
    assertEquals(state.step(bytes(call("finder", parameter("id", "-1.25e2")))), None)
  }

  test("a list of allowed strings keeps a declared null, and a constant that is spelled like another type stays a string") {
    val spec = ujson.read("""{"type":"object","properties":{"units":{"type":["string","null"],"enum":["celsius","fahrenheit"]},
      "level":{"type":["string","null"],"enum":["None","Low"]},"digit":{"type":["string","integer"],"enum":["1","2"]}}}""")
    def arguments(body: String, loose: Set[String]): Seq[ujson.Value] =
      val wire = bytes(call("save", body)).grouped(1).toVector
      val whole = read(Map("save" -> spec), wire, loose = loose).collect { case ResponseEvent.Calls(calls) => calls.map(_.arguments) }.flatten
      whole :+ ujson.read(read(Map("save" -> spec), wire, stream = true, loose = loose).collect { case ResponseEvent.Arguments(s) => s }.mkString)
    val absent = Seq("null", "None").map(word => parameter("units", word) -> ujson.Obj("units" -> ujson.Null))
    val constants = (parameter("units", "celsius") + parameter("level", "None") + parameter("digit", "1")) ->
      ujson.Obj("units" -> "celsius", "level" -> "None", "digit" -> "1")
    for (body, args) <- absent :+ constants; loose <- Seq(Set("save"), Set.empty[String]) do
      assertEquals(arguments(body, loose), Seq[ujson.Value](args, args), clues(body, loose))
    val strict = CoderToolGrammar.start(Map("save" -> compile(spec)), None)
    assert(strict.step(bytes(call("save", constants._1))).exists(_.closed))
    for (body, _) <- absent do assertEquals(strict.step(bytes(call("save", body))), None, body)
  }

  test("raw strings preserve XML framing, complete Unicode scalars and enum membership") {
    val text = "Zürich 😺\n\"001\" & literal </tool_call>"
    val spec = record(Seq("city"), "city" -> ujson.Obj("type" -> "string", "enum" -> ujson.Arr(text, "a", "ab")))
    val state = CoderToolGrammar.start(Map("find" -> compile(spec)), Some("find"))
    val opening = Qwen3CoderXml.opening(Some("find"))
    for body <- Seq(s"<parameter=city>$text</parameter>", s"<parameter=city>\r\n$text\r\n</parameter>") do
      val chunks = bytes(body + "</function>\n</tool_call>").grouped(1).toVector
      assert(step(state, chunks).exists(_.closed))
      assertEquals(read(Map("find" -> spec), chunks, opening), Seq(ResponseEvent.Calls(Seq(ToolCall("find", ujson.Obj("city" -> text))))))
    assertEquals(state.step(bytes(parameter("city", "abc") + "</function>\n</tool_call>")), None)
    val raw = start(Some("find")).step(bytes("<parameter=city>\n")).get
    for broken <- Seq(Seq(0xc0, 0xaf), Seq(0xed, 0xa0, 0x80), Seq(0xf4, 0x90, 0x80, 0x80), Seq(0xf0, 0x9f, 0x3c)) do
      assertEquals(raw.step(broken.map(_.toByte).toArray), None, broken.toString)
  }

  test("UTF-8 function and parameter names remain distinct across token boundaries") {
    val key = "地方😺"
    val spec = record(Seq(key), key -> kind("string"))
    val names = Map("検索" -> spec, "検索先" -> spec)
    val state = CoderToolGrammar.start(names.map((name, schema) => name -> compile(schema)), None)
    for name <- names.keys do
      val wire = call(name, parameter(key, "東京"))
      for chunks <- splits(wire) do
        assert(step(state, chunks).exists(_.closed))
        assertEquals(read(names, chunks), Seq(ResponseEvent.Calls(Seq(ToolCall(name, ujson.Obj(key -> "東京"))))))
    assertEquals(state.step(bytes(call("検", parameter(key, "東京")))), None)
    assertEquals(state.step(bytes(call("検索", parameter("地方", "東京")))), None)
  }

  test("strict integer argument fragments preserve integers beyond double precision and range") {
    val integer = """\s*\{\s*"id"\s*:\s*(-?\d+)\s*\}\s*""".r
    for digits <- Seq("9007199254740993", "-" + "9" * 21, "-" + "9" * 350) do
      val wire = call("finder", parameter("id", digits))
      val chunks = bytes(wire).grouped(5).toVector
      // The schema lets a sampler write 21 digits at most; the reader keeps whatever it is given.
      assertEquals(step(start(), chunks).exists(_.closed), digits.length <= 22, digits)
      val events = read(schemas, chunks, stream = true)
      assertEquals(events.last, ResponseEvent.CallEnd(true))
      events.collect { case ResponseEvent.Arguments(s) => s }.mkString match
        case integer(actual) => assertEquals(BigInt(actual), BigInt(digits))
        case other           => fail(s"expected integer argument, got $other")
  }

  test("sampler masks impossible tokens and EOS across special tags and split UTF-8") {
    val invalid = (0 until 40).map(i => s"!$i")
    val cat = bytes("😺")
    val head = "find>\n<parameter=city>\n"
    val end = "\n</parameter>\n</function>\n"
    val functionEnd = "</function>\n"
    val ordinaryPieces = (Seq("plain text", head, end, functionEnd, "plain text<tool_call>\n", "bad>") ++ invalid).map(bytes) ++
      Seq(cat.take(2), cat.drop(2), Array(0xff.toByte))
    val special = Vector("<tool_call>", "</tool_call>", "<function=", "<think>", "<EOS>", "<reserved>")
    val tokens = (ordinaryPieces ++ special.map(bytes)).toVector
    val vocab = new GrammarVocabulary:
      def vocabSize = tokens.size
      def bytes(id: Int) = tokens(id)
      def isSpecial(id: Int) = id >= ordinaryPieces.size
      def specialToken(s: String) = special.indexOf(s) match
        case -1 => None
        case n  => Some(ordinaryPieces.size + n)
      val stops = Set(specialToken("<EOS>").get)
    def tokenId(piece: Array[Byte]): Int = tokens.indexWhere(_.sameElements(piece)).ensuring(_ >= 0)
    def id(s: String): Int = tokenId(bytes(s))
    val eos = id("<EOS>")
    val greedy = Sampler(SamplingParams.Greedy)
    def pick(sampler: ConstrainedSampler, target: Int, masked: Seq[Int]): Unit =
      val logits = Array.fill(tokens.size)(-20f)
      masked.foreach(logits(_) = 20f)
      logits(target) = 1f
      assertEquals(sampler.sample(logits, greedy), target)
    val selecting = ConstrainedSampler.coder(vocab, choices, None)
    val named = ConstrainedSampler.coder(vocab, Map("ping" -> choices("ping")), Some("ping"))
    val prose = ConstrainedSampler.coder(vocab, choices, None)
    pick(selecting, id("<tool_call>"), Seq(id("<reserved>")))
    pick(selecting, id("<function="), invalid.map(id) :+ eos)
    pick(selecting, id(head), Seq(id("bad>"), eos))
    val first = tokenId(cat.take(2))
    pick(selecting, first, Seq(tokenId(Array(0xff.toByte)), eos))
    pick(selecting, tokenId(cat.drop(2)), Seq(first, eos))
    pick(selecting, id(end), Seq(eos))
    assert(!selecting.closed)
    pick(selecting, id("</tool_call>"), invalid.map(id) :+ eos)
    assert(selecting.closed)
    assert(!named.closed && !prose.closed)
    pick(named, id(functionEnd), Seq(eos, id("<function="), id("plain text")))
    pick(named, id("</tool_call>"), Seq(eos))
    assert(named.closed)
    pick(prose, id("<think>"), Seq(id("<reserved>")))
    pick(prose, id("plain text<tool_call>\n"), Seq(id("<reserved>")))
    pick(prose, eos, Seq(id("bad>")))
    assert(!prose.closed)
  }
