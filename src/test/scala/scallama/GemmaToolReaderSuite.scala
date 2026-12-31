package scallama

import java.nio.charset.StandardCharsets.UTF_8
import scallama.tokenizer.*

class GemmaToolReaderSuite extends munit.FunSuite:
  private val quote = ChatTemplate.Gemma4.quoteMarker
  private val close = "<tool_call|>"
  private val open = "<|tool_call>"
  private def quoted(s: String) = quote + s + quote
  private val tools = Seq("lookup", "next").map(n => ujson.Obj("name" -> n))
  private def native(template: ChatTemplate = ChatTemplate.Gemma4, thinking: Boolean = false, prefill: String = "") =
    ResponseReader(template, thinking, tools, SampledText(prefill))
  private def feed(r: ResponseReader, chunks: Seq[String]) = chunks.flatMap(r.feed) ++ r.finish()
  private def args(out: Seq[ResponseEvent]) = out.collect { case ResponseEvent.Arguments(text) => text }.mkString
  private def content(out: Seq[ResponseEvent]) = out.collect { case ResponseEvent.Content(s) => s }.mkString
  private def ends(out: Seq[ResponseEvent]) = out.collect { case ResponseEvent.CallEnd(ok) => ok }
  private def starts(out: Seq[ResponseEvent]) = out.collect { case ResponseEvent.CallStart(name) => name }
  private val big = "-" + "9" * 350

  test("every UTF-8 and UTF-16 split preserves literal tag text, quoted keys and exact JSON values") {
    val literal = "雪💡\n\u0000\\\"}" + close + open + "<|channel><channel|><|tool_response>"
    val body = s"{${quoted("a 💡:") }:${quoted(literal)},nested:[{n:$big},9007199254740993,-1.32e+8,True,false,None,null,{}],${quoted("")}:[]}"
    val wire = open + "call:lookup" + body + close
    val expected = s"""{"a 💡:":${ujson.Str(literal).render()},"nested":[{"n":$big},9007199254740993,-1.32e+8,true,false,null,null,{}],"":[]}"""
    def check(chunks: Seq[String]): Unit =
      val out = feed(native().automatic, chunks)
      assertEquals(starts(out), Seq("lookup"))
      assertEquals(ends(out), Seq(true))
      assertEquals(args(out), expected)
      assertEquals(content(out), "")
      assert(out.collect { case ResponseEvent.Arguments(s) => s }.forall(_.codePoints().noneMatch(cp => cp >= 0xd800 && cp <= 0xdfff)))
    for at <- 0 to wire.length do check(Seq(wire.take(at), wire.drop(at)))
    check(wire.map(_.toString))
    val bytes = wire.getBytes(UTF_8)
    for at <- 0 to bytes.length do
      val decoder = Utf8Assembler()
      check(Seq(decoder.feed(bytes.take(at)), decoder.feed(bytes.drop(at)), decoder.flush()))
  }

  test("named and required prefills deliver argument deltas before closure and preserve every length cut") {
    val syntax = ChatTemplate.Gemma4.toolSyntax.get
    val named = syntax.opening(Some("lookup"))
    val wire = named + "n:9007199254740993,s:" + quoted("ok") + "}" + close
    for prefill <- Seq("", syntax.opening(None), named) do
      val suffix = wire.stripPrefix(prefill)
      val r = native(prefill = prefill).automatic
      val prefix = (named + "n:9007199254740").stripPrefix(prefill)
      val deltas = r.feed(prefix)
      assertEquals(starts(deltas), Seq("lookup"))
      assertEquals(args(deltas), """{"n":9007199254740""")
      assertEquals(ends(deltas), Nil)
      assertEquals(ends(r.feed(suffix.drop(prefix.length)) ++ r.finish()), Seq(true))
      for at <- 0 until suffix.length do
        val out = feed(native(prefill = prefill).automatic, Seq(suffix.take(at)))
        assert(!ends(out).contains(true))
        if prefill.length + at >= open.length then assertEquals(ends(out), Seq(false))
  }

  test("constrained Gemma rejects malformed native notation and duplicate object keys") {
    val prefix = open + "call:lookup"
    for body <- Seq("{a:1,}", "{a:1,a:2}", "{a:[1,]}", "{a:Truee}", "{a:1e+}", "{a:3.}", "{a:.3}",
        "{a:01}", "{a:Infinity}", "{a:" + quoted("x") + "0}", "{a:<|bad>}", "{a:[}", "{a:0}junk",
        "{" + quoted("bad\ud800") + ":1}", "{q:" + quoted("bad\udc00") + "}") do
      val out = feed(native().automatic, (prefix + body + close).grouped(3).toVector)
      assertEquals(ends(out), Seq(false), body)
    assertEquals(ends(feed(native().automatic, Seq(open + "call:unknown{}" + close))), Seq(false))
  }

  test("an ordinary Gemma call without its closing mark is not a call") {
    val wire = open + "call:lookup{q:1}"
    for reader <- Seq(native(), native().streaming) do
      val out = feed(reader, Seq(wire))
      assertEquals(out.collect { case ResponseEvent.Calls(found) => found }, Nil)
      assertEquals(content(out), wire)
  }

  test("an ordinary Gemma call without the call: prefix is not a call") {
    val wire = open + "lookup{q:1}" + close
    val out = feed(native(), Seq(wire))
    assertEquals(out.collect { case ResponseEvent.Calls(found) => found }, Nil)
    assertEquals(content(out), wire)
  }

  test("an ordinary Gemma call with a missing comma is not a call") {
    val wire = open + "call:lookup{a:1 b:2}" + close
    val out = feed(native(), Seq(wire))
    assertEquals(out.collect { case ResponseEvent.Calls(found) => found }, Nil)
    assertEquals(content(out), wire)
  }

  test("parallel readers withhold only a committed next envelope and keep initial direct-answer prefixes") {
    val xml = "<tool_call><function=lookup></function></tool_call>"
    val json = """<tool_call>{"name":"lookup","arguments":{}}</tool_call>"""
    val gemma = open + "call:lookup{}" + close
    val coder = ChatTemplate.select("qwen3moe", _ => true, Some("<function=f> <parameter=p>")).get
    for (format, first, marker) <- Seq((ChatTemplate.Gemma4, gemma, open), (ChatTemplate.Gemma4Bare, gemma, open),
        (ChatTemplate.Granite4, xml, "<tool_call>"), (coder, xml, "<tool_call>"), (ChatTemplate.Qwen3, json, "<tool_call>")) do
      val second = first.replace("lookup", "next")
      def read(text: String) = feed(native(format).parallel, text.grouped(1).toVector)
      val complete = read(first + " \t\r\n" + second + "\n")
      assertEquals(starts(complete), Seq("lookup", "next"))
      assertEquals(ends(complete), Seq(true, true))
      assertEquals(content(complete), "")
      for n <- 1 until second.length do
        val limited = read(first + "\n " + second.take(n))
        assertEquals(content(limited), "", s"$format at $n")
        assertEquals(ends(limited), Seq(true, false), s"$format at $n")
      assertEquals(ends(read(first + "\t ")), Seq(true))
      assertEquals(content(read("Done " + marker.dropRight(1))), "Done " + marker.dropRight(1))
      val trailing = read(first + " \n<ordinary")
      assertEquals(content(trailing), "<ordinary")
      assertEquals(ends(trailing), Seq(true, false))
  }

  test("Granite keeps thought channels, ordinary XML parsing, and constrained exact integer argument deltas") {
    val fn = ujson.Obj("name" -> "lookup", "parameters" -> ujson.Obj("properties" -> ujson.Obj("n" -> ujson.Obj("type" -> "integer"))))
    val xml = s"<tool_call><function=lookup><parameter=n>$big</parameter></function></tool_call>"
    val r = ResponseReader(ChatTemplate.Granite4, true, Seq(fn)).parallel
    val out = feed(r, ("think " + xml + "</think>\n" + xml).grouped(1).toVector)
    assertEquals(out.collect { case ResponseEvent.Reasoning(s) => s }.mkString, "think " + xml)
    assertEquals(starts(out), Seq("lookup"))
    assertEquals(ends(out), Seq(true))
    assertEquals(args(out), s"""{"n":$big}""")
    val free = feed(native(ChatTemplate.Granite4).streaming,
      Seq("<tool_call><function=lookup><parameter=undeclared>42</parameter></function></tool_call>"))
    assertEquals(free, Seq(ResponseEvent.Calls(Seq(ToolCall("lookup", ujson.Obj("undeclared" -> 42))))))
    val gemma = open + "call:next{}" + close
    val thoughts = feed(native(thinking = true).parallel, ("<|channel>thought\n" + gemma + "<channel|>" + gemma).grouped(1).toVector)
    assertEquals(thoughts.collect { case ResponseEvent.Reasoning(s) => s }.mkString, gemma)
    assertEquals(starts(thoughts), Seq("next"))
  }

  test("Gemma history and declarations quote unsafe keys and replay source integer digits in nested containers") {
    val values = HistoryJson(s"""{"a key":[{"k:2":$big}],"n":9007199254740993,"o":null}""")
    val history = Seq(Message(Role.User, "ask"), Message(Role.Assistant, "", Seq(ToolCall("lookup", values))))
    val spec = ujson.Obj("name" -> "lookup", "parameters" -> ujson.Obj("type" -> "object",
      "properties" -> ujson.Obj("a key" -> ujson.Obj("type" -> "integer"))))
    val rendered = ChatTemplate.Gemma4.render(history, thinking = false, tools = Seq(spec))
    assert(rendered.contains(s"properties:{${quoted("a key")}:{type:${quoted("INTEGER")}}}"))
    assert(rendered.contains(open + s"call:lookup{${quoted("a key")}:[{${quoted("k:2")}:$big}],n:9007199254740993,o:null}" + close))
  }

  test("pre-call narration, calls and results replay in one model turn") {
    val ask = Message(Role.User, "ask")
    val prose = "I will look both up."
    val calls = Seq("lookup", "next").map(ToolCall(_, ujson.Obj()))
    val combined = Message(Role.Assistant, prose, calls)
    val results = Seq(Message(Role.Tool, "one"), Message(Role.Tool, "two"))
    val nativeCalls = calls.map(c => s"${open}call:${c.name}{}$close").mkString
    val nativeResults = calls.zip(results).map { (call, result) =>
      s"<|tool_response>response:${call.name}{value:${quoted(result.content)}}<tool_response|>"
    }.mkString
    val model = "<|turn>user\nask<turn|>\n<|turn>model\n"
    val emptyThought = "<|channel>thought\n<channel|>"
    for template <- Seq(ChatTemplate.Gemma4, ChatTemplate.Gemma4Bare); stable <- Seq(false, true) do
      def render(ms: Seq[Message]) = template.render(ms, thinking = false, stableHistory = stable)
      val emptyPrefill = if template == ChatTemplate.Gemma4 then emptyThought else ""
      val before = model + (if stable then emptyPrefill else "") + prose + nativeCalls
      val immediate = Seq(ask, combined) ++ results
      val replay = before + nativeResults
      assertEquals(render(immediate), replay)
      // Google's E4B Jinja (4ecc2ba6) represents the preamble as its own assistant fragment.
      assertEquals(render(Seq(ask, Message(Role.Assistant, prose), combined.copy(content = "")) ++ results), replay)
      assertEquals(render(Seq(ask, combined)), before + "<|tool_response>")
      val nextUser = Message(Role.User, "again")
      val newTurn = "<turn|>\n<|turn>user\nagain<turn|>\n<|turn>model\n" + emptyPrefill
      assertEquals(render(immediate :+ nextUser), replay + newTurn)
      assertEquals(render(immediate ++ Seq(Message(Role.Assistant, "Found."), nextUser)), replay + "Found." + newTurn)
      assertEquals(render(Seq(ask, combined.copy(content = "  ")) ++ results), model + nativeCalls + nativeResults)
      assertEquals(render(Seq(ask, Message(Role.Assistant, "Only text."), nextUser)),
        model + (if stable then emptyPrefill else "") + "Only text." + newTurn)
  }

  test("reasoning precedes pre-call narration and tool results leave decoding in the existing turn") {
    val call = ToolCall("lookup", ujson.Obj())
    val turn = Message(Role.Assistant, "<|channel>thought\nduplicate<channel|>Checking.", Seq(call), Some("Plan."))
    val messages = Seq(Message(Role.User, "ask"), turn, Message(Role.Tool, "one"))
    val tail = s"<|turn>model\n<|channel>thought\nPlan.\n<channel|>Checking.${open}call:lookup{}$close" +
      s"<|tool_response>response:lookup{value:${quoted("one")}}<tool_response|>"
    val model = ChatTemplate.Gemma4Bare
    assertEquals(model.render(messages, thinking = true), "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nask<turn|>\n" + tail + "<|channel>thought\n")
    assertEquals(model.render(messages, thinking = false), "<|turn>user\nask<turn|>\n" + tail)
  }

  // The rule of the Harmony reader for every native reader whose call marker is a token of its
  // vocabulary: a call opens only where the model sampled that token. The same characters in
  // ordinary text (a user's quotation of the syntax, an echo of it) stay text.
  private val coder = ChatTemplate.select("qwen3moe", _ => true, Some("<function=f> <parameter=p>")).get
  private val sampledFormats = Seq(
    (ChatTemplate.Gemma4, open + "call:lookup{}" + close, open, close, "}" + close),
    (ChatTemplate.Granite4, "<tool_call><function=lookup></function></tool_call>", "<tool_call>", "</tool_call>", "</function>\n</tool_call>"),
    (coder, "<tool_call><function=lookup></function></tool_call>", "<tool_call>", "</tool_call>", "</function>\n</tool_call>"),
    (ChatTemplate.Qwen3, """<tool_call>{"name":"lookup","arguments":{}}</tool_call>""", "<tool_call>", "</tool_call>", "}}\n</tool_call>"),
  )

  private def spans(wire: String, marks: Map[String, Int]): SampledText =
    val found = marks.toVector.flatMap { (text, id) =>
      Iterator.iterate(wire.indexOf(text))(at => wire.indexOf(text, at + 1)).takeWhile(_ >= 0).map(at => SpecialToken(id, at, at + text.length))
    }
    SampledText(wire, found.sortBy(_.from))

  test("a native call opens only at a sampled call marker: the same characters as text stay text") {
    val ids = Map(open -> 48, close -> 49, "<tool_call>" -> 48, "</tool_call>" -> 49)
    for (format, wire, opener, closer, _) <- sampledFormats do
      val controls = Map(ids(opener) -> opener, ids(closer) -> closer)
      def reader = ResponseReader(format, false, tools, controls = controls)
      for (kind, made) <- Seq[(String, ResponseReader)](("whole", reader), ("streaming", reader.streaming),
          ("automatic", reader.automatic), ("parallel", reader.parallel)) do
        val text = made.feed(SampledText("Say " + wire + " to call.")) ++ made.finish()
        assertEquals(text.collect { case c: ResponseEvent.Calls => c }, Nil, s"$format $kind")
        assertEquals(starts(text), Nil, s"$format $kind")
        assertEquals(content(text), "Say " + wire + " to call.", s"$format $kind")
      for (kind, made) <- Seq[(String, ResponseReader)](("whole", reader), ("streaming", reader.streaming),
          ("automatic", reader.automatic), ("parallel", reader.parallel)) do
        val sampled = made.feed(spans(wire, Map(opener -> ids(opener), closer -> ids(closer)))) ++ made.finish()
        val names = sampled.collect { case ResponseEvent.Calls(found) => found.map(_.name) }.flatten ++ starts(sampled)
        assertEquals(names, Seq("lookup"), s"$format $kind")
        assertEquals(content(sampled), "", s"$format $kind")
  }

  test("the engine's reader takes the call markers of its vocabulary and the spans of the opening") {
    import MadeUpGguf.Meta
    for (format, wire, opener, closer, named) <- sampledFormats do
      val markers = Seq("<eos>", opener, closer, ChatTemplate.Gemma4.quoteMarker)
      // GPT-2 spells a space, a newline and a tab as \u0120, \u010a and \u0109.
      val letters = (('!' to '~') ++ Seq('\u0120', '\u010a', '\u0109')).map(_.toString)
      val metadata = Seq(
        "tokenizer.ggml.model" -> Meta.Str("gpt2"),
        "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
        "tokenizer.ggml.tokens" -> Meta.Strings(markers ++ letters),
        "tokenizer.ggml.token_type" -> Meta.Ints(Seq(3, 4, 4, 4) ++ Seq.fill(letters.size)(1)),
      )
      MadeUpGguf.withFile(metadata, Nil) { file =>
        val tokenizer = Tokenizer.fromGguf(file)
        val encoder = PromptEncoder("made up", tokenizer, Some(format), None, None, stableHistory = false, videoRoom = 0)
        val ask = Seq(Message(Role.User, "ask"))
        val text = encoder.reader(Prompt.Chat(ask, tools = tools))
        assertEquals(starts(feed(text.parallel, Seq(wire))) ++ feed(text, Seq(wire)).collect { case ResponseEvent.Calls(c) => c.map(_.name) }.flatten,
          Nil, s"$format")
        val marks = Map(opener -> tokenizer.specialToken(opener).get, closer -> tokenizer.specialToken(closer).get)
        val sampled = encoder.reader(Prompt.Chat(ask, tools = tools))
        assertEquals((sampled.feed(spans(wire, marks)) ++ sampled.finish()).collect { case ResponseEvent.Calls(c) => c.map(_.name) }.flatten,
          Seq("lookup"), s"$format")
        // A demanded call is opened in the prompt: its marker is the engine's, not text.
        val demanded = encoder.reader(Prompt.Chat(ask, tools = tools, choice = ToolChoice.Function("lookup"))).parallel
        assertEquals(starts(demanded.feed(spans(named, marks)) ++ demanded.finish()), Seq("lookup"), s"$format")
      }
  }
