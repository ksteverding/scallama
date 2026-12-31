package scallama.tokenizer

class MistralFormatsReaderSuite extends munit.FunSuite:
  import ResponseEvent.*

  private val marker = "[TOOL_CALLS]"
  private val tools = Seq(ujson.Obj("name" -> "f"), ujson.Obj("name" -> "g"))
  private val args = """{"n":9007199254740993,"x":["]\"[TOOL_CALLS]"]}"""
  private val item = """{"name":"f","arguments":""" + args + ""","id":"aB3456789"}"""
  private val other = """{"name":"g","arguments":{},"id":"987654321"}"""
  private val list = marker + " [" + item + ", " + other + "]"
  private val ids = marker + "f[CALL_ID]aB3456789[ARGS]" + args + marker + "g[CALL_ID]987654321[ARGS]{}"
  private val events = Seq(CallStart("f"), Arguments(args), CallEnd(true), CallStart("g"), Arguments("{}"), CallEnd(true))

  private def template(source: String) = ChatTemplate.select("mistral3", _ => true, Some(source)).get
  private def reader(source: String) = ResponseReader(template(source), false, tools, controls = Map(7 -> marker))

  // The opener inside the quoted argument is also a sampled token.
  private def sampled(text: String): SampledText =
    val starts = text.indices.filter(at => text.startsWith(marker, at))
    SampledText(text, starts.map(at => SpecialToken(7, at, at + marker.length)).toVector)

  private def combined(pieces: Seq[ResponseEvent]): Seq[ResponseEvent] =
    pieces.foldLeft(Vector.empty[ResponseEvent]) { (out, piece) =>
      (out.lastOption, piece) match
        case (Some(Arguments(a)), Arguments(b)) => out.init :+ Arguments(a + b)
        case _ => out :+ piece
    }

  private def checkCalls(calls: Seq[ToolCall]): Unit =
    assertEquals(calls.map(_.name), Seq("f", "g"))
    assertEquals(calls.flatMap(_.id), Seq("aB3456789", "987654321"))
    assertEquals(calls.map(_.argumentsJson), Seq(args, "{}"))

  private def everySplit(source: String, wire: String): Unit =
    val input = sampled(wire)
    for at <- 0 to wire.length do
      def read(r: ResponseReader) = r.feed(input.slice(0, at)) ++ r.feed(input.slice(at, wire.length)) ++ r.finish()
      val whole = read(reader(source))
      assert(whole.forall { case Calls(_) => true; case _ => false }, clues(at, whole))
      checkCalls(whole.collect { case Calls(calls) => calls }.flatten)
      assertEquals(combined(read(reader(source).streaming)), events, at)
      assertEquals(combined(read(reader(source).parallel)), events, at)
    val syntax = template(source).toolSyntax.get
    checkCalls(syntax.parse(wire, tools))
    checkCalls(syntax.parse(wire.stripPrefix(marker), tools))
    val ordinary = reader(source)
    assertEquals(ordinary.feed(wire) ++ ordinary.finish(), Seq(Content(wire)))

  test("Small 3.2 reads each call ID separately from its name and keeps exact integers at every split"):
    everySplit(MistralForms.id, ids)

  test("a single list holds several calls with a quoted closing bracket and opener at every split"):
    everySplit(MistralForms.list, list)

  test("both readers preserve the spelling of decimal arguments"):
    val exact = """{"a":1.23000000000000000001, "b": [3e-04, -0.0]}"""
    val wires = Seq(MistralForms.list -> (marker + "[" + item.replace(args, exact) + "]"),
      MistralForms.id -> (marker + "f[CALL_ID]aB3456789[ARGS]" + exact))
    for (source, wire) <- wires do
      val input = sampled(wire)
      val r = reader(source)
      val calls = (r.feed(input) ++ r.finish()).collect { case Calls(found) => found }.flatten
      assertEquals(calls.map(_.rawArguments), Seq(Some(exact)))
      val stream = reader(source).streaming
      assertEquals(combined(stream.feed(input) ++ stream.finish()), Seq(CallStart("f"), Arguments(exact), CallEnd(true)))

  private def rejected(source: String, wire: String): Unit =
    for r <- Seq(reader(source), reader(source).streaming) do
      val pieces = r.feed(sampled(wire)) ++ r.finish()
      assert(pieces.contains(CallEnd(false)), clues(wire, pieces))
      assert(!pieces.exists {
        case CallStart(_) | Calls(_) | CallEnd(true) => true
        case _ => false
      }, clues(wire, pieces))

  test("a call without an ID is read where its function is offered, as Small 3.2 at times writes it"):
    val wire = sampled(marker + "f[ARGS]" + args)
    val whole = reader(MistralForms.id)
    assertEquals(whole.feed(wire) ++ whole.finish(), Seq(Calls(Seq(ToolCall("f", ujson.read(args))))))
    val live = reader(MistralForms.id).streaming
    assertEquals(combined(live.feed(wire) ++ live.finish()), Seq(CallStart("f"), Arguments(args), CallEnd(true)))

  test("an ID that is short, long or not alphanumeric, and a function nobody offered, announce no call"):
    for header <- Seq("other", "f[CALL_ID]", "f[CALL_ID]123", "f[CALL_ID]1234567890", "f[CALL_ID]a_3456789", "[CALL_ID]123456789") do
      rejected(MistralForms.id, marker + header + "[ARGS]{}")

  test("a list announces no calls until all entries and the closing bracket are valid"):
    val pending = reader(MistralForms.list).streaming
    assertEquals(pending.feed(sampled(list.dropRight(1))), Nil)
    assertEquals(combined(pending.feed("]") ++ pending.finish()), events)
    for bad <- Seq("{}", other.replace("{}", "[]"), other.replace("987654321", "short"),
        other.replace("987654321", "12345678!"), other.replace("\"name\"", "\"wrong\""),
        other.replace("\"name\"", "\"name\":\"f\",\"name\"")) do
      rejected(MistralForms.list, marker + "[" + item + "," + bad + "]")
    rejected(MistralForms.list, list.dropRight(1))
    rejected(MistralForms.list, marker + "[]")
    BoundedJson.atDepth(3)(rejected(MistralForms.list, list))

  test("a list entry without an id is a call, and the server names it"):
    val bare = other.replace(""","id":"987654321"""", "")
    val calls = template(MistralForms.list).toolSyntax.get.parse(marker + "[" + item + "," + bare + "]", tools)
    assertEquals(calls.map(c => c.name -> c.id), Seq("f" -> Some("aB3456789"), "g" -> None))
    rejected(MistralForms.list, marker + "[" + other.replace("\"id\"", "\"ix\"") + "]")

  test("a single constrained choice rejects a list of several calls before announcing the first"):
    val single = reader(MistralForms.list).automatic
    assertEquals(single.feed(sampled(marker + "[" + other + "]")) ++ single.finish(),
      Seq(CallStart("g"), Arguments("{}"), CallEnd(true)))
    val r = reader(MistralForms.list).automatic
    val pieces = r.feed(sampled(list)) ++ r.finish()
    assertEquals(pieces.collect { case CallStart(name) => name }, Nil)
    assertEquals(pieces.collect { case CallEnd(ok) => ok }, Seq(false))

  test("parallel calls belong in the first list and a second list is rejected"):
    val wire = list + marker + "[" + other + "]"
    val r = reader(MistralForms.list).parallel
    val pieces = r.feed(sampled(wire)) ++ r.finish()
    assertEquals(pieces.collect { case CallStart(name) => name }, Seq("f", "g"))
    assertEquals(pieces.collect { case CallEnd(ok) => ok }, Seq(true, true, false))
    assertEquals(template(MistralForms.list).toolSyntax.get.parse(wire, tools), Nil)
