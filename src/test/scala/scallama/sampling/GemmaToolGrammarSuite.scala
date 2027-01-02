package scallama.sampling

import scallama.tokenizer.{ChatTemplate, ResponseEvent, ResponseReader, SampledText, ToolCall, Utf8Assembler}
import java.nio.charset.StandardCharsets.UTF_8

class GemmaToolGrammarSuite extends munit.FunSuite:
  private val q = "<|\"|>"
  private val open = "<|tool_call>"
  private val close = "<tool_call|>"
  private def quoted(s: String): String = q + s + q
  private def kind(t: String) = ujson.Obj("type" -> t)
  private def enumOf(names: String*) = ujson.Obj("enum" -> ujson.Arr.from(names.map(ujson.Str(_))))
  private def items(s: ujson.Value) = ujson.Obj("type" -> "array", "items" -> s)
  private def record(required: Seq[String], ps: (String, ujson.Value)*) =
    ujson.Obj("type" -> "object", "properties" -> ujson.Obj.from(ps), "required" -> ujson.Arr.from(required.map(ujson.Str(_))),
      "additionalProperties" -> false, "description" -> "typed parameters")
  private def compile(s: ujson.Value) = GemmaToolGrammar.compile(s).fold(fail(_), identity)
  private def bytes(s: String) = s.getBytes(UTF_8)
  private def cuts(s: String): Seq[Seq[Array[Byte]]] =
    val b = bytes(s)
    (0 to b.length).map(i => Seq(b.take(i), b.drop(i))) :+ b.map(x => Array(x)).toVector
  private def feed(first: OutputState, chunks: Seq[Array[Byte]]) =
    chunks.foldLeft(Option(first))((s, bs) => s.flatMap(_.step(bs)))
  private val fn = "find_é雪"
  private val row = record(Seq("id"), "id" -> kind("integer"), "active" -> kind("boolean"))
  private val spec = record(Seq("rows", "label"), "label" -> kind("string"), "rows" -> items(row), "empty" -> kind("null"))
  private val tools = Map(fn -> compile(spec), "find" -> compile(record(Nil)))
  private def call(name: String, fields: String) = open + "call:" + name + "{" + fields + "}" + close
  private def auto = GemmaToolGrammar.start(tools, None)
  private def named = GemmaToolGrammar.start(tools, Some(fn))

  test("named, required and automatic prefills validate the same native call at every byte split") {
    // Beyond double precision and as long as a schema lets a sampler write (21 digits).
    val digits = "9007199254740993" + "0" * 5
    assertEquals(feed(named, Seq(bytes(s"rows:[{id:${digits}0}"))), None)
    val raw = "😸 \"q\" \\ x, }] \n" + close + open + "<channel|><|tool_response>"
    val fields = s"rows:[{active:False,id:-$digits}],empty:None," + quoted("label") + ":" + quoted(raw)
    val wire = call(fn, fields)
    val offered = tools.keysIterator.map(n => ujson.Obj("name" -> n)).toVector
    for (first, prefix) <- Seq(auto -> "", named -> (open + "call:" + fn + "{"),
        GemmaToolGrammar.required(tools) -> (open + "call:"), GemmaToolGrammar.afterOpening(tools) -> open);
        chunks <- cuts(wire.stripPrefix(prefix)) do
      assert(feed(first, chunks).exists(s => s.canStop && s.closed && s.atCallEnd), prefix)
      val reader = ResponseReader(ChatTemplate.Gemma4, false, offered, SampledText(prefix)).automatic
      val utf = Utf8Assembler()
      val events = chunks.flatMap(b => reader.feed(utf.feed(b))) ++ reader.feed(utf.flush()) ++ reader.finish()
      assertEquals(events.collect { case ResponseEvent.CallStart(n) => n }, Seq(fn))
      assertEquals(events.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true))
      val json = events.collect { case ResponseEvent.Arguments(s) => s }.mkString
      assert(json.contains("-" + digits), json)
      assertEquals(ujson.read(json)("label").str, raw)
  }

  test("EOS after prose or a complete envelope and never inside a committed call or a partial scalar") {
    val wire = call("find", "")
    for i <- 0 to wire.length do
      val s = auto.step(bytes(wire.take(i))).get
      assertEquals(s.canStop, i < open.length || i == wire.length, s"cut $i")
      assertEquals(s.closed, i == wire.length)
    for i <- 0 until (wire.length - open.length) do
      val state = GemmaToolGrammar.afterOpening(tools).step(bytes(wire.drop(open.length).take(i))).get
      assert(!state.canStop && !state.closed)
    val thought = "<|channel>thought\n" + open + "not a function" + "<channel|>"
    for startThinking <- Seq(false, true) do
      val first = GemmaToolGrammar.start(tools, None, startThinking)
      for chunks <- cuts(thought + "answer <|tool_ca") do assert(feed(first, chunks).exists(s => !s.closed && s.canStop))
      for chunks <- cuts(thought + wire) do assert(feed(first, chunks).exists(_.closed))
    // The prompt may have begun the thought: a marker in it is no call either.
    val begun = GemmaToolGrammar.start(tools, None, thinking = true)
    for chunks <- cuts(open + "not a function" + "<channel|>" + wire) do assert(feed(begun, chunks).exists(_.closed))
    assert(auto.step(bytes("雪").take(2)).exists(!_.canStop))
    assertEquals(auto.step(Array(0x80.toByte)), None)
    assertEquals(auto.step(bytes(wire + wire)), None)
    assertEquals(auto.step(bytes("ordinary" + open + "no call")), None)
  }

  test("required and optional fields, extra keys, raw literal types, brackets and exact number spelling") {
    val label = "label:" + quoted("001")
    for body <- Seq(s"$label,rows:[]", s"rows:[{id:-0},{id:-2,active:true}],$label", s"empty:null,$label,rows:[]") do
      assert(named.step(bytes(body + "}" + close)).exists(_.closed), body)
    for body <- Seq("", "rows:[]", label, s"$label,rows:[],extra:1", s"$label,rows:[],$label", s"$label,rows:[{}]",
        s"$label,rows:[{id:1,wat:2}]", s"$label,rows:[{id:01}]", s"$label,rows:[{id:1e2}]", s"$label,rows:[{id:+1}]",
        s"$label,rows:[{active:yes,id:0}]", s"$label,rows:[{id:2},]", s"$label,rows:[{id:2}] ,", "label:001,rows:[]",
        s"$label,rows:[{id:-}]", s"$label,rows:[{id:2}", s"$label,rows:[] empty:null") do
      assertEquals(named.step(bytes(body + "}" + close)), None, body)
    assertEquals(auto.step(bytes(call("find", "label:" + quoted("unchecked")))), None)
  }

  test("a repeated call can cross the closing and opening markers in the same token") {
    val first = call("find", "")
    val second = call(fn, "rows:[],label:" + quoted("sent"))
    for (entry, prefill) <- Seq(auto -> "", GemmaToolGrammar.required(tools) -> (open + "call:")) do
      val repeat = RepeatedCalls(entry, open, GemmaToolGrammar.afterOpening(tools))
      val suffix = first.stripPrefix(prefill)
      val boundary = repeat.step(bytes(suffix)).get
      assert(boundary.canStop && boundary.atCallEnd && !boundary.closed)
      for chunks <- cuts(suffix + "\n" + second) do
        assert(feed(repeat, chunks).exists(s => s.canStop && s.atCallEnd && !s.closed))
      for size <- 1 until second.length do
        assert(boundary.step(bytes(second.take(size))).exists(s => !s.canStop && !s.atCallEnd))
      assertEquals(boundary.step(bytes("prose")), None)
      assertEquals(boundary.step(bytes(call(fn, ""))), None)
  }

  test("quote delimiter overlaps, reserved scalar spellings, enum continuations and UTF-8 viability") {
    val key = " key:<|\""
    val values = Seq("", "<", "<|", "<|\"", "x<|\"|", "null", "None", "True", "1", "雪😺", "雪😻", open + close)
    val special = compile(record(Seq(key), key -> enumOf(values*)))
    val first = GemmaToolGrammar.start(Map(fn -> special), Some(fn))
    val data = first.step(bytes(quoted(key) + ":" + q)).get
    for value <- values; split <- cuts(value + q + "}" + close) do assert(feed(data, split).exists(_.closed), value)
    for bad <- Seq("false", "nullx", "<|x", "雪🙀") do assertEquals(data.step(bytes(bad + q + "}" + close)), None, bad)
    assertEquals(data.step(Array(0xc3.toByte)), None)
    assertEquals(data.step(bytes("雪") ++ Array(0xed.toByte)), None)
    val partial = data.step(bytes("雪") ++ bytes("😺").take(3)).get
    assert(!partial.canStop && partial.step(bytes(q)).isEmpty)
    assertEquals(first.step(bytes(" key:")), None)
  }

  test("strict preflight reports unrepresentable nested keys, raw delimiters, and unsupported schema paths") {
    val bad = Seq(items(record(Nil, ("a" + q) -> kind("string"))) -> "properties.a",
      items(enumOf("ok", "x" + q + "y")) -> "items.enum", kind("text") -> "text",
      ujson.Obj("type" -> "integer", "multipleOf" -> 2) -> "multipleOf", ujson.Obj("type" -> ujson.Arr()) -> ".type",
      ujson.Obj("const" -> ("x" + q)) -> ".const",
      (1 to 65).foldLeft[ujson.Value](kind("integer"))((s, _) => items(s)) -> "depth")
    for (value, reason) <- bad do
      val err = GemmaToolGrammar.compile(record(Nil, "x" -> value)).left.toOption.get
      assert(err.contains("properties.x") && err.contains(reason), err)
    assert(GemmaToolGrammar.compile(items(kind("integer"))).isLeft)
    assert(GemmaToolGrammar.validName("a-雪.2") && GemmaToolGrammar.validName("界" * 64))
    for badName <- Seq("", "x" * 65, "first name", "call:x", "{", q, "\ud800") do assert(!GemmaToolGrammar.validName(badName))
  }

  test("unions, constants, references and bounds hold in Gemma's notation, with keys in any order") {
    val spec = ujson.read("""{"type":"object","required":["a","b"],"properties":{
      "a":{"anyOf":[{"$ref":"#/$defs/cat"},{"$ref":"#/$defs/dog"},{"type":"string","maxLength":3},{"type":"null"}]},
      "b":{"type":"array","items":{"type":["integer","number"],"minimum":0,"maximum":9},"minItems":1,"maxItems":3},
      "c":{"enum":["x",1,12]},"d":{"type":"object","additionalProperties":{"type":"integer"}}},
      "$defs":{"cat":{"type":"object","properties":{"kind":{"const":"cat"},"lives":{"type":"integer"}},"required":["kind","lives"]},
        "dog":{"type":"object","properties":{"kind":{"const":"dog"},"lives":{"type":"string"}},"required":["kind"]}}}""")
    val state = GemmaToolGrammar.start(Map(fn -> compile(spec)), Some(fn))
    def closes(body: String) = feed(state, bytes(body + "}" + close).map(Array(_)).toVector).exists(_.closed)
    for body <- Seq(s"b:[1,2.5,3],a:{lives:9,kind:${quoted("cat")}}", s"a:{kind:${quoted("dog")},lives:${quoted("no")}},b:[0]",
        s"a:${quoted("abc")},b:[9],c:12", "a:None,b:[1],c:1,d:{" + quoted("k") + ":4,m:5}") do assert(closes(body), body)
    for body <- Seq(s"b:[1],a:{lives:9,kind:${quoted("dog")}}", s"a:{kind:${quoted("cat")}},b:[0]", s"a:${quoted("abcd")},b:[9]", "a:null,b:[]",
        "a:null,b:[1,2,3,4]", "a:null,b:[10]", "a:null,b:[1],c:121", "a:null,b:[1],d:{m:1.5}", "a:true,b:[1]") do assert(!closes(body), body)
  }

  test("strict dictionary parameters accept zero, one and two entries of their value type") {
    val spec = ujson.Obj("type" -> "object", "additionalProperties" -> kind("integer"))
    val state = GemmaToolGrammar.start(Map("save" -> compile(spec)), None)
    val offered = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "save", "parameters" -> spec, "strict" -> true)))
    for (body, args) <- Seq("" -> ujson.Obj(), "one:1" -> ujson.Obj("one" -> 1),
        "one:1,two:-2" -> ujson.Obj("one" -> 1, "two" -> -2)) do
      val wire = call("save", body)
      for chunks <- cuts(wire) do assert(feed(state, chunks).exists(_.closed), body)
      val reader = ResponseReader(ChatTemplate.Gemma4, false, offered)
      assertEquals((reader.feed(wire) ++ reader.finish()).collect { case ResponseEvent.Calls(calls) => calls }.flatten,
        Seq(ToolCall("save", args)))
    for bad <- Seq("one:1.5", "one:true", "one:None") do
      assertEquals(state.step(bytes(call("save", bad))), None, bad)
  }

  test("a mixed ordinary call permits native numbers, arbitrary quoted keys and bounded nested collections") {
    val mixed = tools.updated("ordinary", GemmaToolGrammar.loose(ujson.Obj("properties" -> ujson.Obj("v" -> kind("number")))))
    val state = GemmaToolGrammar.start(mixed, None)
    val payload = "数:-1.2e+3," + quoted("") + ":[" + quoted("True") + ",True,None,{},[]]," + quoted(close + "<|") + ":{}"
    for chunks <- cuts(call("ordinary", payload)) do assert(feed(state, chunks).exists(_.closed))
    val longKey = quoted("<|x" * 10000)
    assert(state.step(bytes(call("ordinary", longKey + ":true"))).exists(_.closed))
    for body <- Seq("n:01", "n:1e", "x:NaN", "a:1," + quoted("a") + ":2", "x:{a:1,a:2}", "x:[]x", "x:bare") do
      assertEquals(state.step(bytes(call("ordinary", body))), None, body)
    assert(state.step(bytes(call("ordinary", "x:" + "[" * 63 + "null" + "]" * 63))).exists(_.closed))
    assertEquals(state.step(bytes(call("ordinary", "x:" + "[" * 64 + "null" + "]" * 64))), None)
    assertEquals(state.step(bytes(call(fn, payload))), None)
    val key = state.step(bytes(open + "call:ordinary{")).get
    assertEquals(key.step(Array(0xf4.toByte)), None)
  }
