package scallama.sampling

import java.nio.charset.StandardCharsets.UTF_8

class JsonGrammarSuite extends munit.FunSuite:
  private def grammar(schema: ujson.Value): JsonGrammar = JsonGrammar.compile(schema).fold(fail(_), identity)
  private def typed(kind: String): JsonGrammar = grammar(ujson.Obj("type" -> kind))
  private def bytes(s: String): Array[Byte] = s.getBytes(UTF_8)
  private def raw(values: Int*): Array[Byte] = values.map(_.toByte).toArray

  private def accepts(g: JsonGrammar, json: String): Unit =
    val input = bytes(json)
    for split <- 0 to input.length do
      val prefix = g.start.step(input.take(split)).getOrElse(fail(s"rejected $json at split $split"))
      assert(prefix.step(input.drop(split)).exists(_.complete), s"$json split at $split")
    val singles = input.foldLeft(Option(g.start))((state, byte) => state.flatMap(_.step(Array(byte))))
    assert(singles.exists(_.complete), json)

  private def rejects(g: JsonGrammar, prefixes: String*): Unit =
    prefixes.foreach(p => assertEquals(g.start.step(bytes(p)), None, p))

  test("scalar completion, continuation and JSON whitespace") {
    val integer = typed("integer")
    for n <- Seq("0", "-0", "1", " \t-12345\r\n", "123456789012345678900") do accepts(integer, n)
    for p <- Seq("", "\n", "-") do assert(integer.start.step(bytes(p)).exists(!_.complete), p)
    rejects(integer, "00", "-01", "+", ".1", "1.", "1e", "- ", "1 2", "\u000b", "\u00a0", "٠")
    val bool = typed("boolean")
    accepts(bool, " true\r")
    accepts(bool, "false")
    rejects(bool, "True", "truth", "fa lse", "falsex", "true\ntrue")
    val nil = typed("null")
    accepts(nil, "null")
    assert(nil.start.step(bytes("nul")).exists(!_.complete))
    rejects(nil, "nil", "nU", "null0")
  }

  test("strings retain UTF-8 and escape state across arbitrary splits") {
    val g = typed("string")
    val escapes = """\"\\\/\b\f\n\r\t\u0000\u007F\uD83d\uDE03"""
    accepts(g, "\"" + "¢雪😃" + escapes + "\"")
    for cp <- Seq(0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xffff, 0x10000, 0x10ffff) do
      accepts(g, "\"" + Character.toString(cp) + "\"")
    val inside = g.start.step(bytes("\"")).get
    for broken <- Seq(raw(0x80), raw(0xc0), raw(0xc1), raw(0xe0, 0x9f), raw(0xed, 0xa0),
        raw(0xf0, 0x8f), raw(0xf4, 0x90), raw(0xf5), raw(0xff), raw(0xc2, 0x7f), raw(0xf0, 0x90, 34)) do
      assertEquals(inside.step(broken), None, broken.toSeq)
    assert(inside.step(raw(0xe2, 0x82)).exists(!_.complete))
    for bad <- Seq("\\x", "\\uG", "\\udc", "\\uD800x", "\\uD800\\U", "\\uD800\\uDB", "\n", "\t", "\u001f") do
      assertEquals(inside.step(bytes(bad)), None, bad)
    assertEquals(g.start.step(raw(0xef)), None)
  }

  test("enum tries prune impossible bytes even inside a character or escape") {
    val g = grammar(ujson.Obj("enum" -> ujson.Arr("", "x", "xy", "😀", "é", "\n")))
    for s <- Seq("", "x", "xy", "😀", "é", "\\u00E9", "\\uD83D\\ude00", "\\n", "\\u000a", "\\u0078y") do
      accepts(g, "\"" + s + "\"")
    rejects(g, "\"z", "\"xz", "\"xy\\", "\"\\t", "\"\\u1", "\"\\u00f", "\"\\uD9", "\"\\ud83d\\uDe1", "\"😀x")
    val inside = g.start.step(bytes("\"")).get
    for partial <- Seq(raw(0xc2), raw(0xe2), raw(0xf1), raw(0xf0, 0x90), raw(0xf0, 0x9f, 0x99)) do
      assertEquals(inside.step(partial), None, partial.toSeq)
    val payload = bytes("\"x")
    val fork = g.start.step(payload).get
    payload(1) = 'z'.toByte
    assertEquals(fork.step(bytes("z")), None)
    assert(fork.step(bytes("\"")).exists(_.complete))
    assert(fork.step(bytes("y\"")).exists(_.complete))
    assert(!fork.step(raw()).get.complete)
  }

  test("every byte admitted at an enum prefix begins a valid spelling") {
    // Deliberately insert scalars out of order, with adjacent keys and gaps at UTF-8 boundaries.
    val values = Seq("😀", "ÿ", "", "a", "🚀", "\n", "Ā", "/", "é", "b", "\u007f", "€")
    val g = grammar(ujson.Obj("enum" -> ujson.Arr.from(values)))
    def hex(unit: Char): Seq[String] =
      f"${unit.toInt}%04x".foldLeft(Seq("\\u")) { (before, digit) =>
        for prefix <- before; letter <- Seq(digit, digit.toUpper).distinct yield prefix + letter
      }
    def spellings(s: String): Seq[String] =
      val escaped = s.foldLeft(Seq(""))((before, unit) => for p <- before; h <- hex(unit) yield p + h)
      val plain = s match
        case "\n" => Seq("\\n")
        case "/"  => Seq("/", "\\/")
        case _    => Seq(s)
      plain ++ escaped
    val edges = for
      value <- values
      form  <- spellings(value)
      path = bytes(form + "\"").toVector
      i <- path.indices
    yield path.take(i) -> path(i)
    val inside = g.start.step(bytes("\"")).get
    for (prefix, expected) <- edges.groupMap(_._1)(_._2) do
      val state = inside.step(prefix.toArray).getOrElse(fail(prefix.toString))
      val legal = (0 to 255).map(_.toByte).filter(b => state.step(Array(b)).isDefined).toSet
      assertEquals(legal, expected.toSet, prefix.toString)
  }

  test("object members follow declaration order and may skip optional fields") {
    val schema = ujson.read("""{"type":"object","properties":{"":{"type":"null"},"α":{"type":"string","enum":["y"]},
      "abc":{"type":"array","items":{"type":"integer"}},"abcd":{"type":"boolean"}},"required":["abc","α"],"additionalProperties":false}""")
    val g = grammar(schema)
    schema("properties")("abc") = ujson.Obj("type" -> "null")
    accepts(g, """{"\u03b1":"\u0079", "abc" : [ 0, -12 ] }""")
    accepts(g, """{"":null,"α":"y","abc":[],"abcd":false}""")
    rejects(g, "{}", """{"ab""", """{"α":"y"}""", """{"α":"z""", """{"α":"y","α""",
      """{"α":"y","abcd""", """{"α":"y","abc":[],"a""" + "\"", """{"α":"y","abc":[],"abcd":true,""",
      """{"α":"y","abc":[],}""", """{"α" "y" """, """{"α":"y" "abc" """)
    val empty = grammar(ujson.read("""{"type":"object","properties":{}}"""))
    accepts(empty, "{ \t}")
    rejects(empty, "{\"", "{,", "{}{}")
  }

  test("arrays resume the enclosing grammar at the closing delimiter") {
    val g = grammar(ujson.read("""{"type":"array","items":{"type":"object","properties":{
      "x":{"type":"array","items":{"type":"null"}}},"required":[]}}"""))
    for s <- Seq("[]", "[{}]", """[{"x":[null,null]}, {}, {"x":[]}]""") do accepts(g, s)
    rejects(g, "[,", "[{},]", "[{}{}", "[[]", """[{"x":[null,]}""", """[{"x":[nux""", "[{}]]")
  }

  test("unsupported and malformed schema constructs identify the offending field") {
    val errors = Seq(
      "true" -> "$", """{"properties":{}}""" -> "type", """{"type":["string",null]}""" -> "type", """{"type":[]}""" -> "type",
      """{"$ref":"#"}""" -> "$ref", """{"type":"text"}""" -> "text", """{"type":"integer","minimum":"0"}""" -> "minimum",
      """{"type":"boolean","enum":["a"]}""" -> "enum", """{"enum":[]}""" -> "enum",
      """{"enum":["a",[2]]}""" -> "enum", """{"enum":"a"}""" -> "enum", """{"type":"string","pattern":"a"}""" -> "pattern",
      """{"type":"array"}""" -> "items", """{"type":"array","items":[]}""" -> "items",
      """{"type":"array","items":{"type":"object","properties":{"p":{"type":"null","foo":1}}}}""" -> "items.properties.p.foo",
      """{"type":"object","properties":2}""" -> "properties",
      """{"type":"object","properties":{},"additionalProperties":true}""" -> "additionalProperties",
      """{"type":"object","properties":{},"additionalProperties":{}}""" -> "additionalProperties",
      """{"type":"object","properties":{},"required":["missing"]}""" -> "required",
      """{"type":"object","properties":{},"required":false}""" -> "required",
      """{"type":"object","properties":{},"required":[2]}""" -> "required",
      """{"type":"object","properties":{"a":{"type":"null"}},"required":["a","a"]}""" -> "required",
      """{"type":"object","oneOf":[]}""" -> "oneOf")
    for (schema, field) <- errors do
      assert(JsonGrammar.compile(ujson.read(schema)).left.toOption.exists(_.contains(field)), schema)
    assert(JsonGrammar.compile(ujson.Obj("enum" -> ujson.Arr(0xd800.toChar.toString))).isLeft)
  }

  test("title and description annotate schemas at any level") {
    val schema = ujson.read("""{"type":"object","title":"Answer","description":"A response","properties":{
      "title":{"enum":["yes"],"description":"Allowed value","title":"Title"}},"required":["title"]}""")
    val g = grammar(schema)
    accepts(g, """{"title":"yes"}""")
    rejects(g, "{}", """{"title":"Title""", """{"description""")
    for key <- Seq("title", "description"); bad <- Seq(ujson.Null, ujson.Num(1), ujson.Arr()) do
      schema("properties")("title")(key) = bad
      assert(JsonGrammar.compile(schema).left.toOption.exists(_.contains("properties.title." + key)))
      schema("properties")("title")(key) = "annotation"
  }

  test("schema compilation bounds depth and reports the location of an over-deep member") {
    def nested(levels: Int): ujson.Value =
      (1 until levels).foldLeft[ujson.Value](ujson.Obj("type" -> "integer")) { (child, i) =>
        if i % 2 == 0 then ujson.Obj("type" -> "array", "items" -> child)
        else ujson.Obj("type" -> "object", "properties" -> ujson.Obj("x" -> child))
      }
    assert(JsonGrammar.compile(nested(64)).isRight)
    for levels <- Seq(65, 1000) do
      val message = JsonGrammar.compile(nested(levels)).left.toOption.getOrElse(fail(s"accepted depth $levels"))
      assert(message.contains(".properties.x") && message.contains("depth"), message)
  }

  test("anyObject admits arbitrary keys, nested values and full JSON numbers") {
    val g = JsonGrammar.anyObject
    accepts(g, "{}")
    accepts(g, """ {"": [true, false, null, [], {}, {"\u2603": "😃"}], "a\"b": -0.5e+2} """)
    for n <- Seq("0", "-0", "142", "-0.0", "0e0", "10E-123", "-1.23e+045") do accepts(g, "{\"n\":" + n + "}")
    for n <- Seq("01", "-00", "+1", "-.1", "1.", "3e", "3e+", "3e-", ".5", "NaN", "1 2", "1e3.4") do
      rejects(g, "{\"n\":" + n + "}")
    rejects(g, "[", "1", "true", "null", "\"", "{a", "{\"a\":}", "{\"a\":[],}",
      "{\"a\":[1,]}", "{\"a\":{,}}", "{\"a\":1 \"b\"", "{\"a\":{}}[]")
    for p <- Seq("{", "{\"a\":[]", "{\"a\":1e+", "{\"a\":-") do assert(g.start.step(bytes(p)).exists(!_.complete), p)
  }

  test("anyObject bounds open containers and restores the depth available to siblings") {
    val g = JsonGrammar.anyObject
    val arrays = "[" * 63
    val objects = "{\"z\":" * 63
    val json = "{\"a\":" + arrays + "\"" + "x" * 32768 + "\"" + "]" * 63 + ",\"b\":" + objects + "0" + "}" * 64
    assert(g.start.step(bytes(json)).exists(_.complete))
    for prefix <- Seq(arrays, objects) do
      val deepest = g.start.step(bytes("{\"a\":" + prefix)).get
      for opener <- Seq("[", "{") do assertEquals(deepest.step(bytes(opener)), None)
      assert(deepest.step(bytes("null")).isDefined)
  }

  test("a reply opens with its value, and white space between tokens is bounded") {
    val g = grammar(ujson.read("""{"type":"object","properties":{"city":{"type":"string"},
      "tags":{"type":"array","items":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}},
      "required":["city","tags"]}"""))
    for lead <- Seq(" ", "\n", "\r\n", "\t") do
      assertEquals(g.reply.step(bytes(lead)), None, lead)
      assert(g.start.step(bytes(lead)).isDefined, lead)
    // Inside the object a run of blanks takes at most two line breaks and 16 columns on each of three lines.
    val inside = g.reply.step(bytes("{")).get
    assert(inside.step(bytes(" " * 16 + "\n" + "\t" * 15 + "\r\n" + " " * 16)).isDefined)
    val random = scala.util.Random(7)
    for _ <- 1 to 2000 do
      val run = Seq.fill(3 * 16 + 3)(Seq(' ', '\t', '\r', '\n')(random.nextInt(4))).mkString
      assertEquals(inside.step(bytes(run)), None, run)
    assertEquals(inside.step(bytes("\n\n\n")), None)
    assertEquals(inside.step(bytes("\r\n\r\n\r\n")), None)
    assertEquals(inside.step(bytes(" " * 17)), None)
    val deeper = g.reply.step(bytes("""{"city":"x","tags":[{"n":""")).get
    assert(deeper.step(bytes(" " * 32)).isDefined)
    assertEquals(deeper.step(bytes(" " * 33)), None)
    // Inside a string blanks are text, and a run starts afresh after every token.
    assert(g.reply.step(bytes("{\"city\":\"" + " " * 200 + "\"")).isDefined)
    assert(g.reply.step(bytes("{\n\n" + " " * 16 + "\"city\"\n\n" + " " * 16 + ":\n\n" + " " * 16 + "\"\"")).isDefined)
  }

  test("pretty-printed and compact replies are both accepted") {
    val g = grammar(ujson.read("""{"type":"object","properties":{"city":{"type":"string"},
      "tags":{"type":"array","items":{"type":"object","properties":{"n":{"type":"integer"},
      "deep":{"type":"array","items":{"type":"array","items":{"type":"boolean"}}}},"required":["n"]}}},
      "required":["city","tags"]}"""))
    val value = ujson.read("""{"city":"Paris","tags":[{"n":1,"deep":[[true,false],[]]},{"n":-2}]}""")
    def complete(text: String) = g.reply.step(bytes(text)).exists(_.complete)
    assert(complete(ujson.write(value)))
    for indent <- Seq(1, 2, 4, 8) do assert(complete(ujson.write(value, indent = indent)), indent)
    assert(complete(ujson.write(value, indent = 4).replace("    ", "\t")))
    assert(complete(ujson.write(value, indent = 2).replace("\n", "\r\n")))
    assert(complete("{ \"city\" : \"Paris\" , \"tags\" : [ ] }"))
    assert(complete("{\n\n  \"city\": \"Paris\",\n\n  \"tags\": []\n\n}"))
    assert(JsonGrammar.anyObject.reply.step(bytes(ujson.write(value, indent = 4))).exists(_.complete))
  }

  test("numbers take the digits JavaScript writes for a double, and no more") {
    val g = JsonGrammar.anyObject
    def number(n: String) = g.reply.step(bytes("{\"n\":" + n + "}")).exists(_.complete)
    // Number.MAX_SAFE_INTEGER, 1e20 and 0.1 + 0.2 as JSON.stringify writes them, the extremes of a double,
    // and the longest fixed notation below one.
    for n <- Seq("9007199254740991", "100000000000000000000", "-999999999999999999999", "0.30000000000000004",
        "0.000001234567890123456", "1.7976931348623157e+308", "5e-324", "-2.2250738585072014E-308") do
      assert(number(n), n)
    for n <- Seq("1" + "0" * 21, "0." + "1" * 23, "1e1000", "1e-0001", "1.5E+1234") do assert(!number(n), n)
    val integer = typed("integer")
    accepts(integer, "9" * 21)
    rejects(integer, "9" * 22, "-" + "9" * 22)
    // At the last digit an integer can only end, so a sampler closes it there.
    val full = integer.reply.step(bytes("1" * 21)).get
    assert(full.complete && Seq("0", ".", "e").forall(c => full.step(bytes(c)).isEmpty))
  }
