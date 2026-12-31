package scallama.sampling

import scallama.tokenizer.{ChatTemplate, ResponseEvent, ResponseReader}
import java.nio.charset.StandardCharsets.UTF_8

class LlamaTypedToolSuite extends munit.FunSuite:
  private def parameters(key: String, kind: String): JsonGrammar =
    JsonGrammar.compile(ujson.Obj("type" -> "object", "required" -> ujson.Arr(key),
      "properties" -> ujson.Obj(key -> ujson.Obj("type" -> kind)))).fold(fail(_), identity)

  private val tools = Map("find_shipment" -> parameters("order", "string"), "find" -> parameters("id", "integer"))
  private val offered = tools.keysIterator.map(n => ujson.Obj("name" -> n)).toVector
  private val initial = AutoToolGrammar(ChatTemplate.Llama3, tools, false).get
  private val args = """{"order":"AX17"}"""
  private val typed = """{"type": "function", "function": "find_shipment", "parameters": """ + args + "}"

  private def state(chunks: Seq[String]): Option[OutputState] =
    chunks.foldLeft(Option(initial))((here, chunk) => here.flatMap(_.step(chunk.getBytes(UTF_8))))

  private def pieces(chunks: Seq[String]): Seq[ResponseEvent] =
    val reader = ResponseReader(ChatTemplate.Llama3, false, offered).automatic
    chunks.flatMap(reader.feed) ++ reader.finish()

  private def splits(text: String): Seq[Seq[String]] =
    (0 to text.length).map(i => Seq(text.take(i), text.drop(i))) :+ text.map(_.toString)

  test("the observed Llama 3.1 header and its name alias select the declared tool") {
    val spaced = "\t{\r\n\"type\"\t:\n\"function\" \r,\t\"name\"\n: \"find_shipment\" , \"parameters\" : " + args + " }"
    for wire <- Seq(typed, spaced, "<think>look it up</think>" + typed); chunks <- splits(wire) do
      assert(state(chunks).exists(s => s.canStop && s.closed), wire)
      val out = pieces(chunks)
      assertEquals(out.collect { case ResponseEvent.CallStart(name) => name }, Seq("find_shipment"))
      assertEquals(out.collect { case ResponseEvent.Arguments(s) => s }.mkString, args)
      assertEquals(out.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true))
      assert(!out.exists { case ResponseEvent.Content(_) => true; case _ => false })
    assert(state(Seq(typed.replace("find_shipment", "find").replace(args, """{"id":1}"""))).exists(_.closed))
    for bad <- Seq(typed.replace("find_shipment", "lost"), typed.replace("find_shipment", "find"),
        typed.replace(args, "{}"), typed.replace(args, """{"order":17}"""), typed + "More") do
      assertEquals(state(Seq(bad)), None, bad)
  }

  test("type alone, nonliteral headers and other second keys remain ordinary JSON") {
    val ordinary = Seq("""{"type":"function"}""", """{"type":"function","nameplate":"iron"}""",
      """{"type":"function","status":1,"name":"find_shipment","parameters":{}}""",
      """{"type":"function","type":"function","function":"find","parameters":{}}""",
      """{"type":"Function","function":"find","parameters":{}}""", """{"type":{},"name":"find"}""",
      """{"type":"function ","name":"find"}""", """{"type":"function","functionality":true}""",
      """{"type":"func\u0074ion","name":"find"}""", """{"year":2026,"name":"find"}""")
    for wire <- ordinary; chunks <- splits(wire) do
      assert(state(chunks).exists(s => s.canStop && !s.closed), wire)
      val out = pieces(chunks)
      assert(out.forall { case ResponseEvent.Content(_) => true; case _ => false }, out)
      assertEquals(out.collect { case ResponseEvent.Content(s) => s }.mkString, wire)
  }

  test("EOS and truncation change classification exactly at the end of the second literal key") {
    for key <- Seq("\"name\"", "\"function\"") do
      val header = "{\n\"type\" : \"function\"\r\n, " + key
      val call = header + """: "find_shipment", "parameters": """ + args + "}"
      for end <- 0 until call.length do
        val prefix = call.take(end)
        val chunks = prefix.map(_.toString)
        val out = pieces(chunks)
        val text = end < header.length
        assert(state(chunks).exists(s => !s.closed && s.canStop == text), prefix)
        if text then
          assertEquals(out, if prefix.isEmpty then Nil else Seq(ResponseEvent.Content(prefix)), prefix)
        else
          assertEquals(out.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(false), prefix)
          assert(!out.exists { case ResponseEvent.Content(_) => true; case _ => false }, prefix)
  }
