package scallama.sampling

import java.nio.charset.StandardCharsets.UTF_8
import scala.annotation.tailrec
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.DurationInt
import scala.io.Source
import scala.util.{Random, Using}
import scallama.tokenizer.{ChatTemplate, Message, Role}

class JsonSchemaSuite extends munit.FunSuite:
  import SchemaCheck.*

  private def grammar(schema: String): JsonGrammar = JsonGrammar.compile(ujson.read(schema)).fold(fail(_), identity)
  private def bytes(s: String): Array[Byte] = s.getBytes(UTF_8)
  private def whole(g: JsonGrammar, json: String): Boolean = g.reply.step(bytes(json)).exists(_.complete)
  private def problem(schema: String): String =
    JsonGrammar.compile(ujson.read(schema)).left.toOption.getOrElse(fail(s"accepted $schema"))

  private lazy val clients: Seq[(String, ujson.Value)] =
    Using.resource(Source.fromResource("schemas/clients.json"))(s => ujson.read(s.mkString)).obj.toSeq

  test("a number has JSON's grammar with a bounded length, and an integer has none of the rest") {
    val number = grammar("""{"type":"number"}""")
    for n <- Seq("0", "-0", "-0.0", "142", "0.30000000000000004", "1e3", "-1.5E-07", "0e0") do assert(whole(number, n), n)
    for n <- Seq("01", "+1", ".5", "5.", "1e", "1e+", "--1", "NaN", "Infinity", "0x1", "1" + "0" * 21, "0." + "1" * 23, "1e1000", "\"1\"") do
      assert(!whole(number, n), n)
    assert(!number.reply.step(bytes("12")).get.closed && !number.reply.step(bytes("1.5")).get.closed)
    for n <- Seq("1.0", "1e3") do assert(!whole(grammar("""{"type":"integer"}"""), n), n)
  }

  test("an integer between bounds is exactly one of those between them") {
    for (low, high) <- Seq((0, 9), (3, 27), (-5, 5), (-120, -7), (100, 100), (0, 0), (-10, 111)) do
      val g = grammar(s"""{"type":"integer","minimum":$low,"exclusiveMaximum":${high + 1}}""")
      for n <- -1300 to 1300 do assertEquals(whole(g, n.toString), n >= low && n <= high, clues(low, high, n))
    // The digits of a bound are taken as they were written, beyond the precision of a double.
    val long = scallama.tokenizer.BoundedJson.read("""{"type":"integer","minimum":1,"maximum":9223372036854775807}""", 8).toOption.get
    val g = JsonGrammar.compile(long).fold(fail(_), identity)
    assert(whole(g, "9223372036854775807") && !whole(g, "9223372036854775808") && !whole(g, "0"))
  }

  test("a number between bounds stays between them at every digit") {
    val g = grammar("""{"type":"number","exclusiveMinimum":0,"maximum":2.25}""")
    for n <- Seq("0.1", "2.25", "2.250", "0." + "0" * 21 + "1", "1", "2.2499999") do assert(whole(g, n), n)
    for n <- Seq("0", "0.0", "-0.1", "2.26", "2.2500001", "3", "1e0") do assert(!whole(g, n), n)
    // No digit leads to where no number is left: after "2.2" only a point has been passed that still fits.
    assertEquals(g.reply.step(bytes("2.26")), None)
    assertEquals(g.reply.step(bytes("3")), None)
    val negative = grammar("""{"type":"number","minimum":-1.5,"exclusiveMaximum":-1}""")
    for n <- Seq("-1.5", "-1.01") do assert(whole(negative, n), n)
    for n <- Seq("-1", "-1.51", "1.2", "0", "-0") do assert(!whole(negative, n), n)
    for bad <- Seq("""{"type":"integer","minimum":3,"maximum":2}""", """{"type":"integer","exclusiveMinimum":1,"exclusiveMaximum":2}""") do
      assert(problem(bad).contains("no number"), bad)
  }

  test("a constant or a value of a mixed list is written in one way only") {
    val mixed = grammar("""{"enum":["1",1,12,-1.5,true,null,"ok"]}""")
    for v <- Seq("\"1\"", "1", "12", "-1.5", "true", "null", "\"ok\"") do assert(whole(mixed, v), v)
    for v <- Seq("false", "2", "121", "1.0", "\"12\"", "-1") do assert(!whole(mixed, v), v)
    // One is complete and can still become twelve; twelve is the end.
    assert(!mixed.reply.step(bytes("1")).get.closed && mixed.reply.step(bytes("12")).get.closed)
    assert(whole(grammar("""{"const":"x"}"""), "\"x\"") && !whole(grammar("""{"const":"x"}"""), "\"y\""))
    val typed = grammar("""{"type":["string","integer"],"enum":["a",3,2.5,null]}""")
    assert(whole(typed, "\"a\"") && whole(typed, "3") && !whole(typed, "2.5") && !whole(typed, "null"))
    for (bad, why) <- Seq("""{"const":{"a":1}}""" -> "const", """{"enum":[[1]]}""" -> "enum", """{"enum":[1],"minimum":0}""" -> "minimum",
        """{"type":"integer","const":"a"}""" -> "const") do
      assert(problem(bad).contains(why), bad)
  }

  test("alternatives are followed side by side until the text decides") {
    val g = grammar("""{"type":"array","items":{"anyOf":[
      {"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]},
      {"type":"object","properties":{"name":{"type":"string"},"size":{"type":"number"}},"required":["name","size"]},
      {"type":"integer"},{"type":"number"},{"type":["string","null"]}]}}""")
    for v <- Seq("""[{"name":"a","age":1},{"name":"a","size":1.5}]""", "[1,1.5,1e3,null,\"x\"]") do assert(whole(g, v), v)
    for v <- Seq("""[{"name":"a","age":1.5}]""", """[{"name":"a","age":1,"size":2}]""", "[true]", """[{"age":1}]""") do assert(!whole(g, v), v)
    // Every element fits two alternatives. Kept apart they would double each time.
    assert(whole(g, Seq.fill(5000)("7").mkString("[", ",", "]")))
  }

  test("nested alternatives that never decide stay bounded") {
    val pair = """{"anyOf":[{"type":"object","properties":{"a":{"$ref":"#/$defs/n"},"b":{"type":"integer"}}},
      {"type":"object","properties":{"a":{"$ref":"#/$defs/n"},"c":{"type":"integer"}}}]}"""
    val g = grammar(s"""{"$$ref":"#/$$defs/n","$$defs":{"n":$pair}}""")
    val open = g.reply.step(bytes("{\"a\":" * 40)).get
    assert(open.step(bytes("{" + "}" * 41)).exists(_.complete))
  }

  test("an optional or repeated part of a schema that contains itself ends at the depth limit") {
    val tree = """{"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array","items":{"$ref":"#"}}},"required":["v","kids"]}"""
    val g = grammar(tree)
    assert(whole(g, """{"v":1,"kids":[{"v":2,"kids":[]},{"v":3,"kids":[{"v":4,"kids":[]}]}]}"""))
    val deep = "{\"v\":1,\"kids\":["
    assert(whole(g, deep * 32 + "]}" * 32))
    // At the last level the list has to stay empty.
    assertEquals(g.reply.step(bytes(deep * 32 + "{")), None)
    val chain = grammar("""{"$ref":"#/$defs/link","$defs":{"link":{"type":"object","properties":{"next":{"$ref":"#/$defs/link"},"n":{"type":"null"}}}}}""")
    val last = chain.reply.step(bytes("{\"next\":" * 63 + "{")).get
    assertEquals(last.step(bytes("\"ne")), None)
    assert(last.step(bytes("\"n\":null" + "}" * 64)).exists(_.complete))
    for (bad, why) <- Seq(
        """{"$ref":"#"}""" -> "leads back to itself",
        """{"$ref":"#/$defs/a","$defs":{"a":{"anyOf":[{"$ref":"#/$defs/b"},{"type":"null"}]},"b":{"$ref":"#/$defs/a"}}}""" -> "leads back to itself",
        """{"type":"object","properties":{"next":{"$ref":"#"}},"required":["next"]}""" -> "maximum depth",
        """{"type":"array","minItems":1,"items":{"$ref":"#"}}""" -> "maximum depth",
        """{"$ref":"#/$defs/missing"}""" -> "missing", """{"$ref":"https://example.com/x.json"}""" -> "$ref",
        """{"$ref":"#/$defs/a","minLength":1,"$defs":{"a":{"type":"string"}}}""" -> "minLength") do
      // Following such a circle without a limit never ends, and the test would not either.
      val said = Await.result(Future(problem(bad)), 20.seconds)
      assert(said.contains(why), clues(bad, said))
  }

  test("a reference that doubles at every step is refused before it is followed") {
    val steps = (0 until 30).map(i => s""""s$i":{"anyOf":[{"$$ref":"#/$$defs/s${i + 1}"},{"$$ref":"#/$$defs/s${i + 1}"}]}""")
    val schema = s"""{"$$ref":"#/$$defs/s0","$$defs":{${steps.mkString(",")},"s30":{"type":"null"}}}"""
    assert(problem(schema).contains("alternatives"), problem(schema))
  }

  test("a reference finds its target as a JSON pointer in a URL") {
    val g = grammar("""{"type":"object","properties":{"a":{"$ref":"#/$defs/List%5Ba~1b%5D"},"b":{"$ref":"#/properties/a"},
      "c":{"$ref":"#/definitions/x/anyOf/1"}},"required":["a","b","c"],
      "$defs":{"List[a/b]":{"type":"boolean"}},"definitions":{"x":{"anyOf":[{"type":"null"},{"type":"integer"}]}}}""")
    assert(whole(g, """{"a":true,"b":false,"c":5}"""))
  }

  test("a root reference to what is no object leaves the tool as it was written") {
    for elsewhere <- Seq("true", "[1]", "\"text\"") do
      val schema = ujson.read(s"""{"$$ref":"#/$$defs/A","$$defs":{"A":$elsewhere}}""")
      assertEquals(scallama.tokenizer.DeclaredTypes.dereferenced(schema), schema)
      val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "save", "parameters" -> schema))
      for template <- Seq(ChatTemplate.Gemma4, scallama.tokenizer.templates.Qwen3Coder("")) do
        assert(template.render(Seq(Message(Role.User, "hi")), false, Seq(tool)).contains("save"))
  }

  test("a JSON pointer array index is 0 or digits without a leading zero") {
    val root = ujson.read("""{"$defs":{"xs":[{"type":"string"},{"type":"integer"}]}}""")
    def target(pointer: String) = scallama.tokenizer.DeclaredTypes.target(root, pointer)
    assertEquals(target("#/$defs/xs/0"), Some(ujson.Obj("type" -> "string")))
    assertEquals(target("#/$defs/xs/1"), Some(ujson.Obj("type" -> "integer")))
    for bad <- Seq("#/$defs/xs/00", "#/$defs/xs/01", "#/$defs/xs/+1", "#/$defs/xs/-0", "#/$defs/xs/-1") do
      assertEquals(target(bad), None, bad)
    assert(JsonGrammar.compile(ujson.read("""{"$ref":"#/$defs/xs/1","$defs":{"xs":[{"type":"string"},{"type":"integer"}]}}""")).isRight)
    assert(JsonGrammar.compile(ujson.read("""{"$ref":"#/$defs/xs/01","$defs":{"xs":[{"type":"string"},{"type":"integer"}]}}""")).isLeft)
  }

  test("the lengths of strings and arrays are held, counted in characters and items") {
    val g = grammar("""{"type":"string","minLength":2,"maxLength":3}""")
    for v <- Seq("ab", "abc", "😀é", "\\ud83d\\ude00\\n", "\\u0041bc") do assert(whole(g, "\"" + v + "\""), v)
    for v <- Seq("", "a", "😀", "\\ud83d\\ude00", "abcd", "\\u0041bcd") do assert(!whole(g, "\"" + v + "\""), v)
    val list = grammar("""{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2}""")
    assertEquals(Seq("[]", "[1]", "[1,2]", "[1,2,3]").map(whole(list, _)), Seq(false, true, true, false))
    assert(whole(grammar("""{"type":"array","items":{"type":"integer"},"maxItems":0}"""), "[]"))
    assertEquals(grammar("""{"type":"array","items":{"type":"integer"},"maxItems":0}""").reply.step(bytes("[1")), None)
    for bad <- Seq("""{"type":"string","minLength":3,"maxLength":2}""", """{"type":"string","maxLength":-1}""",
        """{"type":"array","items":{"type":"null"},"minItems":1.5}""") do assert(JsonGrammar.compile(ujson.read(bad)).isLeft, bad)
  }

  test("an open schema takes any value and a dictionary any name") {
    val any = grammar("""{"type":"object","properties":{"x":{"title":"X"}},"required":["x"]}""")
    for v <- Seq("1", "null", "[{\"a\":[]}]", "\"s\"") do assert(whole(any, s"""{"x":$v}"""), v)
    val counts = grammar("""{"type":"object","additionalProperties":{"type":"integer"}}""")
    for v <- Seq("{}", """{"a":1,"b c":2}""") do assert(whole(counts, v), v)
    val anything = grammar("""{"type":"object","description":"extra"}""")
    for v <- Seq("{}", """{"a":[1.5,{"b":null}]}""") do assert(whole(anything, v), v)
    assert(!whole(anything, "[]"))
    // Some clients write the list of required names even where there is none.
    assert(whole(grammar("""{"type":"object","required":[]}"""), """{"a":1}"""))
    val empty = grammar("""{"type":"object","required":[],"additionalProperties":false}""")
    assert(whole(empty, "{}") && !whole(empty, """{"a":1}"""))
    for bad <- Seq("""["a"]""", "[1]", "true") do assert(problem(s"""{"type":"object","required":$bad}""").contains("$.required"), bad)
    for v <- Seq("""{"a":1.5}""", """{"a":"b"}""", """{a:1}""") do assert(!whole(counts, v), v)
  }

  test("oneOf needs alternatives that exclude each other") {
    def tagged(a: String, b: String) = s"""{"oneOf":[{"type":"object","properties":{"kind":$a,"n":{"type":"integer"}},"required":["kind"]},
      {"type":"object","properties":{"kind":$b,"n":{"type":"string"}},"required":["kind"]}]}"""
    val g = grammar(tagged("""{"const":"a"}""", """{"enum":["b","c"]}"""))
    assert(whole(g, """{"kind":"a","n":1}""") && whole(g, """{"kind":"c","n":"x"}""") && !whole(g, """{"kind":"a","n":"x"}"""))
    assert(whole(grammar("""{"oneOf":[{"type":"integer"},{"type":"string"},{"type":"null"}]}"""), "null"))
    for bad <- Seq(tagged("""{"const":"a"}""", """{"enum":["b","a"]}"""), tagged("""{"type":"string"}""", """{"const":"a"}"""),
        """{"oneOf":[{"type":"integer"},{"type":"number"}]}""", """{"oneOf":[{"const":1},{"enum":[2,1]}]}""") do
      assert(problem(bad).contains("oneOf"), bad)
  }

  test("what only describes a value is let through, and what would silently not hold is refused by name") {
    val noted = """{"$schema":"http://json-schema.org/draft-07/schema#","$id":"x","type":"string","default":7,"examples":["a"],"format":"email",
      "deprecated":true,"readOnly":false,"writeOnly":true,"$comment":"c","contentEncoding":"base64","contentMediaType":"image/png"}"""
    assert(whole(grammar(noted), "\"not a mail address\""))
    for (key, value) <- Seq("pattern" -> "\"a\"", "multipleOf" -> "2", "uniqueItems" -> "true", "prefixItems" -> "[]", "contains" -> "{}",
        "minProperties" -> "1", "patternProperties" -> "{}", "not" -> "{}", "if" -> "{}", "dependentRequired" -> "{}", "nullable" -> "true",
        "minimun" -> "1");
        base <- Seq(""""type":"string"""", """"type":"integer"""", """"type":"array","items":{"type":"null"}""", """"type":"object","properties":{}""") do
      assert(problem(s"""{$base,"$key":$value}""").contains("$." + key), key)
    for (bad, why) <- Seq("""{"type":"string","minimum":1}""" -> "minimum", """{"allOf":[{"type":"string"},{"type":"string"}]}""" -> "allOf",
        """{"anyOf":[{"type":"string"}],"type":"string"}""" -> "type", """{"anyOf":[]}""" -> "anyOf",
        """{"type":"object","properties":{"a":{"type":"object","properties":{},"additionalProperties":true}}}""" -> "properties.a.additionalProperties") do
      assert(problem(bad).contains(why), clues(bad, problem(bad)))
    assert(whole(grammar("""{"allOf":[{"type":"integer"}],"default":1}"""), "5"))
  }

  test("the schemas that LangChain and the Vercel AI SDK send are held as they are") {
    assert(clients.size > 10, clients.size)
    val (patterns, held) = clients.partition(_._1 == "zod patterns")
    for (name, schema) <- held do
      val g = JsonGrammar.compile(schema).fold(why => fail(s"$name: $why"), identity)
      if schema.obj.contains("type") then assert(GemmaToolGrammar.compile(schema).isRight, name)
      written(g.reply, 40, name).foreach(text => assert(follows(schema, ujson.read(text), schema), clues(name, text)))
    for (name, schema) <- patterns do assert(JsonGrammar.compile(schema).left.exists(_.contains("properties.mail.pattern")), name)
  }

  test("whatever a grammar lets through follows its schema, and no prefix is a dead end") {
    for schema <- Seq(
        """{"type":"number","minimum":-3.75,"exclusiveMaximum":12.5}""", """{"type":"integer","minimum":-250,"maximum":1999}""",
        """{"type":"array","items":{"type":["integer","string","null"],"minimum":3,"maxLength":2},"minItems":2,"maxItems":4}""",
        """{"$ref":"#/$defs/e","$defs":{"e":{"anyOf":[{"type":"number"},{"type":"object","properties":{"op":{"enum":["+","*"]},
          "l":{"$ref":"#/$defs/e"},"r":{"$ref":"#/$defs/e"}},"required":["op","l","r"]}]}}}""",
        """{"type":"object","additionalProperties":{"type":"array","items":{"const":3},"maxItems":2}}""",
        """{"enum":[10,1,100,"10",false,null,-7.25]}""") do
      val value = ujson.read(schema)
      written(grammar(schema).reply, 200, schema).foreach(text => assert(follows(value, ujson.read(text), value), clues(schema, text)))
  }

  /** Texts written at random, each byte one that the grammar allows. */
  private def written(first: JsonState, count: Int, what: String): Seq[String] =
    val random = Random(11)
    @tailrec def write(state: JsonState, text: Vector[Byte]): String =
      val legal = (0 to 255).filter(b => state.byte(b).isDefined)
      if state.closed || state.complete && (text.size > 300 || random.nextInt(4) == 0) then String(text.toArray, UTF_8)
      else
        assert(legal.nonEmpty, clues(what, "dead end after", String(text.toArray, UTF_8)))
        assert(text.size < 50000, what)
        val ends = legal.filter(b => b == '"' || b == ']' || b == '}')
        val solid = legal.filter(b => b > ' ')
        val next = if ends.nonEmpty && (text.size > 300 || random.nextInt(6) == 0) then ends.head
                   else if solid.nonEmpty then solid(random.nextInt(solid.size)) else legal(random.nextInt(legal.size))
        write(state.byte(next).get, text :+ next.toByte)
    Seq.fill(count)(write(first, Vector.empty))

/** What the supported keywords mean, written down a second time and for a finished value. */
private object SchemaCheck:
  def follows(schema: ujson.Value, value: ujson.Value, root: ujson.Value): Boolean =
    val fields = schema.obj
    def is(name: String): Boolean = (name, value) match
      case ("string", _: ujson.Str) | ("boolean", _: ujson.Bool) | ("null", ujson.Null) | ("array", _: ujson.Arr) | ("object", _: ujson.Obj) | ("number", _: ujson.Num) => true
      case ("integer", ujson.Num(n)) => n.isWhole
      case _ => false
    def bound(key: String)(holds: (Double, Double) => Boolean) = value.numOpt.forall(n => fields.get(key).forall(b => holds(n, b.num)))
    def size(key: String, actual: Option[Int])(holds: (Int, Int) => Boolean) = actual.forall(n => fields.get(key).forall(b => holds(n, b.num.toInt)))
    fields.get("$ref").forall(r => follows(scallama.tokenizer.DeclaredTypes.target(root, r.str).get, value, root)) &&
      fields.get("anyOf").forall(_.arr.exists(follows(_, value, root))) &&
      fields.get("oneOf").forall(_.arr.count(follows(_, value, root)) == 1) &&
      fields.get("type").forall(t => t.arrOpt.fold(is(t.str))(_.exists(n => is(n.str)))) &&
      fields.get("enum").forall(_.arr.contains(value)) && fields.get("const").forall(_ == value) &&
      bound("minimum")(_ >= _) && bound("maximum")(_ <= _) && bound("exclusiveMinimum")(_ > _) && bound("exclusiveMaximum")(_ < _) &&
      size("minLength", value.strOpt.map(s => s.codePointCount(0, s.length)))(_ >= _) &&
      size("maxLength", value.strOpt.map(s => s.codePointCount(0, s.length)))(_ <= _) &&
      size("minItems", value.arrOpt.map(_.size))(_ >= _) && size("maxItems", value.arrOpt.map(_.size))(_ <= _) &&
      value.arrOpt.forall(items => fields.get("items").forall(s => items.forall(follows(s, _, root)))) &&
      value.objOpt.forall { members =>
        val known = fields.get("properties").flatMap(_.objOpt).fold(Map.empty[String, ujson.Value])(_.toMap)
        fields.get("required").forall(_.arr.forall(k => members.contains(k.str))) && members.forall { (name, v) =>
          known.get(name).orElse(fields.get("additionalProperties")) match
            case Some(ujson.False)                    => false
            case Some(s) if s.objOpt.isDefined        => follows(s, v, root)
            case _                                    => true
        }
      }
