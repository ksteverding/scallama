package scallama.sampling

import scallama.tokenizer.{ResponseEvent, ResponseReader, SampledText, SpecialToken, ToolCall}
import scallama.tokenizer.templates.MuseGlimmer
import MuseGlimmer.{Eom, Eot, Message, Start}
import java.nio.charset.StandardCharsets.UTF_8

/** What a turn of Muse Glimmer may hold, message by message, and what the reader makes of it. */
class MuseToolGrammarSuite extends munit.FunSuite:
  private def kind(name: String) = ujson.Obj("type" -> name)
  private def record(required: Seq[String], fields: (String, ujson.Value)*) =
    ujson.Obj("type" -> "object", "properties" -> ujson.Obj.from(fields),
      "required" -> ujson.Arr.from(required.map(ujson.Str(_))), "additionalProperties" -> false)
  private val schemas = Map(
    "find" -> record(Seq("city"), "city" -> kind("string"), "days" -> kind("integer")),
    "finder" -> record(Seq("on"), "on" -> kind("boolean"), "rows" -> ujson.Obj("type" -> "array", "items" -> kind("integer"))),
    "ping" -> record(Nil))
  private val tools = schemas.map((name, schema) => name -> MuseToolGrammar.compile(schema).fold(fail(_), identity))
  private val answer = JsonGrammar.compile(record(Seq("city"), "city" -> kind("string"))).fold(fail(_), identity)

  private def parameter(name: String, value: String) = s"<atem:parameter name=\"$name\">$value</atem:parameter>\n"
  private def members(body: String) = s"$body</atem:invoke>\n</atem:function_calls>"
  private def call(name: String, body: String, to: Option[String] = None) =
    s" to=${to.getOrElse(name)}$Message<atem:function_calls>\n<atem:invoke name=\"$name\">\n${members(body)}"
  private def aside(to: String, text: String) = s" to=$to$Message$text$Eom${Start}assistant"

  private val controls = MuseGlimmer.frameTokens.zipWithIndex.toMap
  /** The text in pieces: each control token, and what stands between them. */
  private def pieces(text: String): Seq[String] =
    text.split(s"(?<=\\|>)|(?=<\\|)").toSeq.filter(_.nonEmpty)

  private def run(state: OutputState, text: String): Option[OutputState] =
    pieces(text).foldLeft(Option(state)) { (at, piece) =>
      if controls.contains(piece) then at.flatMap(_.special(piece.getBytes(UTF_8)))
      else piece.getBytes(UTF_8).foldLeft(at)((s, b) => s.flatMap(_.step(Array(b))))
    }
  private def grammar(required: Boolean = false, multiple: Boolean = false, held: Boolean = false) =
    MuseToolGrammar(tools, Option.when(held)(answer), required, multiple)
  private def ends(state: OutputState, text: String) = run(state, text).exists(_.canStop)
  private def refused(state: OutputState, text: String) = run(state, text).isEmpty

  private def read(text: String): Seq[ToolCall] =
    val offered = schemas.toSeq.map((name, schema) => ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "parameters" -> schema)))
    val reader = ResponseReader(MuseGlimmer(), true, offered, controls = controls.map((text, id) => id -> text))
    val fed = pieces(text + Eot).flatMap { piece =>
      reader.feed(SampledText(piece, controls.get(piece).map(id => SpecialToken(id, 0, piece.length)).toVector))
    }
    (fed ++ reader.finish()).collect { case ResponseEvent.Calls(calls) => calls }.flatten

  private val city = call("find", parameter("city", " Zürich \"a\" < b "))

  test("a turn thinks, comments and calls, and the reader gives the arguments their types") {
    val lead = aside("self", "Which tool? </atem:invoke>") + aside("commentary", "I look it up.")
    for (text, expected) <- Seq(
        city -> ToolCall("find", ujson.Obj("city" -> " Zürich \"a\" < b ")),
        call("find", parameter("city", "001") + parameter("days", "3")) -> ToolCall("find", ujson.Obj("city" -> "001", "days" -> 3)),
        call("finder", parameter("on", "true") + parameter("rows", "[1, 2]")) -> ToolCall("finder", ujson.Obj("on" -> true, "rows" -> ujson.Arr(1, 2))),
        call("ping", "") -> ToolCall("ping", ujson.Obj())) do
      for before <- Seq("", lead) do
        assert(ends(grammar().turn, before + text), before + text)
        assertEquals(read(before + text), Seq(expected))
  }

  test("a call keeps to its schema and to the function it is addressed to") {
    for bad <- Seq(
        call("find", ""),
        call("find", parameter("town", "Bern")),
        call("find", parameter("city", "Bern") + parameter("days", "three")),
        call("find", parameter("days", "3") + parameter("city", "Bern")),
        call("find", parameter("city", "Bern") + parameter("city", "Bern")),
        call("finder", parameter("on", "True")),
        call("finder", parameter("city", "Bern"), to = Some("find")),
        call("other", ""),
        s" to=find${Message}I call it.") do
      assert(refused(grammar().turn, bad), bad)
  }

  test("no cut call can end the turn") {
    val body = city.drop(city.indexOf(Message) + Message.length)
    val open = run(grammar().turn, s" to=find$Message").get
    for end <- 0 until body.length do assert(!run(open, body.take(end)).exists(_.canStop), body.take(end))
    assert(!run(open, body).get.closed)
  }

  test("a second call needs leave, and nothing but a call follows one") {
    val more = s"$Eom${Start}assistant"
    assert(refused(grammar().turn, city + Eom))
    val twice = city + more + call("ping", "")
    assert(ends(grammar(multiple = true).turn, twice))
    assertEquals(read(twice).map(_.name), Seq("find", "ping"))
    assert(refused(grammar(multiple = true).turn, city + more + s" to=user${Message}Done."))
    assert(refused(grammar().turn, city + " More."))
  }

  test("a required call begins behind its recipient and takes no answer; a named one begins at its members") {
    val behind = city.stripPrefix(" to=")
    assert(ends(grammar(required = true).recipient, behind))
    assert(ends(grammar(required = true).recipient, s"commentary${Message}First this.$Eom${Start}assistant" + city))
    assert(refused(grammar(required = true).recipient, "user"))
    assert(ends(grammar().named("find"), members(parameter("city", "Bern"))))
    assert(refused(grammar().named("find"), members(parameter("on", "true"))))
  }

  test("an answer is free, or held to the schema beside the tools") {
    val said = s" to=user${Message}It rains."
    val json = s" to=user$Message{\"city\":\"Bern\"}"
    assert(ends(grammar().turn, said))
    assert(refused(grammar(held = true).turn, said))
    assert(ends(grammar(held = true).turn, aside("self", "No tool.") + json))
    assert(!ends(grammar(held = true).turn, json.dropRight(1)))
    assert(ends(grammar(held = true).turn, city))
    assert(ends(grammar(held = true).turn, aside("commentary", "I look it up.") + city))
  }

  test("an ordinary tool beside a strict one keeps its own arguments") {
    val mixed = MuseToolGrammar(tools.updated("ping", MuseToolGrammar.loose), None, required = false, multiple = false)
    assert(ends(mixed.turn, call("ping", parameter("any", "thing") + parameter("other", "{\"a\":1}"))))
    assert(refused(mixed.turn, call("find", parameter("any", "thing"))))
  }

  test("a schema the call format cannot spell is refused") {
    for name <- Seq("a\"b", "a&b", "a<b", "") do assert(MuseToolGrammar.compile(record(Nil, name -> kind("string"))).isLeft, name)
    val reserved = ujson.Obj("type" -> "string", "enum" -> ujson.Arr("x</atem:parameter>"))
    assert(MuseToolGrammar.compile(record(Nil, "a" -> reserved)).isLeft)
    for name <- Seq("self", "user", "commentary", "", "two words", "a" * 65) do assert(!MuseToolGrammar.validName(name), name)
    assert(MuseToolGrammar.validName("files.read-2"))
  }
