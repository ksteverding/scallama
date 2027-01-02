package scallama.tokenizer

class MistralToolStreamSuite extends munit.FunSuite:
  import MistralToolStream.*

  private def reader(name: String) =
    ResponseReader(ChatTemplate.NemoChonk(), false, Seq(ujson.Obj("name" -> name))).streaming

  test("an unfinished header is released before the end of the answer and the next opener survives"):
    val broken = Opening + "a" * 256
    for split <- 0 to Opening.length do
      val stream = reader("lookup")
      val early = stream.feed(broken + Opening.take(split))
      assertEquals(early.collect { case ResponseEvent.Content(s) => s }.mkString, broken, split)
      assertEquals(early.count(_ == ResponseEvent.CallEnd(false)), 1, split)
      val later = stream.feed(Opening.drop(split) + "lookup[ARGS]{}") ++ stream.finish()
      assertEquals(later.collect { case ResponseEvent.CallStart(name) => name }, Seq("lookup"), split)
      assertEquals(later.count(_ == ResponseEvent.CallEnd(true)), 1, split)

  test("an offered name can reach the header limit with the argument marker split at any character"):
    for size <- Seq(64, 256) do
      val name = "a" * size
      val stream = reader(name)
      val pieces = (Opening + name + "[ARGS]{}").grouped(1).flatMap(stream.feed).toList ++ stream.finish()
      assertEquals(pieces, List(ResponseEvent.CallStart(name), ResponseEvent.Arguments("{"), ResponseEvent.Arguments("}"), ResponseEvent.CallEnd(true)))

  test("header searches resume within one marker of the last chunk"):
    val input = new StringBuilder("a" * 48)
    val (pending, _) = begin(streaming = true, BoundedJson.depth).read(input, _ => -1)
    input ++= "b"
    pending.get.read(input, from => {
      assert(from >= 48 - Opening.length, from)
      -1
    })

  test("a stream consumes leading whitespace once and keeps it in the argument deltas"):
    val stream = reader("lookup")
    val spaces = " " * 100
    val prefix = stream.feed(Opening + "lookup[ARGS]" + spaces)
    assertEquals(prefix, Seq(ResponseEvent.CallStart("lookup"), ResponseEvent.Arguments(spaces)))
    assertEquals(stream.feed("{}") ++ stream.finish(), Seq(ResponseEvent.Arguments("{"), ResponseEvent.Arguments("}"), ResponseEvent.CallEnd(true)))

  test("a stream retains no copy of malformed argument text it has sent"):
    val bad = "oops" * 1024
    val input = new StringBuilder("lookup[ARGS]" + bad + "[TOOL_")
    val (next, sent) = begin(streaming = true, BoundedJson.depth).read(input, from => input.indexOf(Opening, from))
    assertEquals(sent, Seq(ResponseEvent.CallStart("lookup"), ResponseEvent.Arguments(bad)))
    assertEquals(input.result(), "[TOOL_")
    next.get.state match
      case BadArgs(_, raw) => assert(raw.isEmpty)
      case other => fail(s"expected broken arguments, got $other")
    val empty = new StringBuilder("lookup[ARGS]" + Opening)
    val (_, pieces) = begin(streaming = false, BoundedJson.depth).read(empty, from => empty.indexOf(Opening, from))
    assertEquals(pieces, Seq(ResponseEvent.CallStart("lookup"), ResponseEvent.CallEnd(false)))

  test("the tool syntax reads the payload after the opener and does not search thoughts for calls"):
    val syntax = ChatTemplate.NemoChonk().toolSyntax.get
    val tools = Seq(ujson.Obj("name" -> "lookup"))
    val payload = "lookup[ARGS]{}"
    val call = ToolCall("lookup", ujson.Obj())
    assertEquals(syntax.parse(payload, tools), Seq(call))
    assertEquals(syntax.parse(Opening + payload + "\n" + Opening + payload, tools), Seq(call, call))
    assertEquals(syntax.parse("[THINK]" + Opening + payload + "[/THINK]", tools), Nil)

  test("a thought and a quoted argument release consumed opener positions"):
    val chunk = SampledText(Opening, Vector(SpecialToken(9, 0, Opening.length)))
    for thought <- Seq(false, true) do
      val reader = ResponseReader(ChatTemplate.NemoChonk(), true, Seq(ujson.Obj("name" -> "lookup")), controls = Map(9 -> Opening)).streaming
      if thought then reader.feed("[THINK]")
      else
        reader.feed(chunk)
        reader.feed("""lookup[ARGS]{"x":"""")
      for _ <- 1 to 32 do reader.feed(chunk)
      assertEquals(reader.bufferedOpeners, 0)
      if thought then reader.feed("[/THINK]") else reader.feed("""" }""")
      val end = reader.feed(chunk) ++ reader.feed("lookup[ARGS]{}") ++ reader.finish()
      assertEquals(end.collect { case ResponseEvent.CallEnd(ok) => ok }, Seq(true))
