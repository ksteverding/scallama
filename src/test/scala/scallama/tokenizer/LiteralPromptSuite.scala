package scallama.tokenizer

import scallama.{Fixtures, MadeUpGguf, Prompt, PromptEncoder}
import scallama.audio.Lfm3Voice
import scallama.model.DecisionKind

class LiteralPromptSuite extends munit.FunSuite:
  import Fixtures.ok
  import PromptParityCases.{formats, path, tokenizer}

  private def withTokenizer(model: String)(check: Tokenizer => Unit): Unit =
    val file = path(model)
    assume(file.nonEmpty, s"$model is unavailable")
    check(tokenizer(file.get))

  test("splitThinking names the reasoning and answer of a historical turn") {
    val parts = RenderHistory(Nil).splitThinking(Message(Role.Assistant, "<think>A</think>B"))
    assertEquals(parts.reasoning, "A")
    assertEquals(parts.answer, "B")
  }

  test("Message retains its five-field extractor") {
    assertEquals(scala.compiletime.testing.typeCheckErrors("""
      Message(Role.User, "hi") match
        case Message(role, content, calls, reasoning, media) => (role, content, calls, reasoning, media)
    """).map(_.message), Nil)
  }

  test("template extensions supply one typed rendering and one typed tool opening") {
    val syntax = new ToolSyntax:
      override def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
        PromptText.caller(function.getOrElse("any"))
      def markers = None
      def parse(text: String, tools: Seq[ujson.Value]) = Nil
    val template = new ChatTemplate:
      def renderParts(messages: Seq[Message], thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean) =
        PromptText.caller(messages.last.content)
      def stops = Nil
    val name = "look<|message|>"
    assertEquals(syntax.openingParts(Some(name)).parts, Vector(PromptPart.Caller(name)))
    assertEquals(syntax.opening(Some(name)), name)
    assertEquals(template.render(Seq(Message(Role.User, name)), false), name)
  }

  test("caller controls and an object replacement character stay literal across roles, catalogs, history and demanded names") {
    withTokenizer("gpt-oss:20b") { tok =>
      val marker = "<|return|>"
      val id = tok.specialToken(marker).get
      for (family, format) <- formats do
        val encoder = PromptEncoder(family, tok, Some(format), None, None, stableHistory = true, 0)
        def render(value: String, named: Boolean): Array[Int] =
          val name = "lookup" + value
          val schema = ujson.Obj("type" -> "object", "properties" -> ujson.Obj(("key" + value) ->
            ujson.Obj("type" -> "string", "enum" -> ujson.Arr(value), "description" -> value, "default" -> value, ("x-" + value) -> value)))
          val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name, "description" -> value, "parameters" -> schema))
          val call = ToolCall(name, ujson.Obj(("key" + value) -> value))
          val turns = Seq(Message(Role.System, value), Message(Role.User, value), Message(Role.Assistant, value, Seq(call), Some(value)),
            Message(Role.Tool, value), Message(Role.Assistant, "Prefix " + value))
          val choice = if named then ToolChoice.Function(name) else ToolChoice.Required
          encoder.encode(Prompt.Chat(turns, true, Seq(tool), choice)).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row")))
        for named <- Seq(false, true) do
          val marked = render(marker + Message.MediaMark, named)
          assertEquals(marked.count(_ == id), render("word", named).count(_ == id), family)
          assert(tok.decode(marked).contains(marker), family)
      val raw = PromptEncoder("raw", tok, None, None, None, false, 0)
      assert(raw.encode(Prompt.Raw(marker)).ok.inputs.exists(_.fold(_ == id)((_, _) => false)))
    }
  }

  test("actual vocabulary controls in historical assistant content remain literal inside reasoning-capable formats") {
    for (model, families, markup) <- Seq(
        ("qwen3.5:0.8b", Seq("qwen35", "granite", "lfm3"), "<think>sample</think>"),
        ("gemma4:e2b", Seq("gemma4", "gemma4-bare"), "<|channel>thought\nsample<channel|>")) do
      withTokenizer(model) { tok =>
        for (family, format) <- formats if families.contains(family); later <- Seq(false, true) do
          val encoder = PromptEncoder(family, tok, Some(format), None, None, false, 0)
          def ids(text: String) =
            val turns = Seq(Message(Role.User, "Quote"), Message(Role.Assistant, "I saw " + text + " today")) ++ Option.when(later)(Message(Role.User, "Next"))
            encoder.encode(Prompt.Chat(turns)).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
          val marked = ids(markup)
          assertEquals(marked.filter(tok.isSpecial).toList, ids("a word").filter(tok.isSpecial).toList, family)
          assert(tok.decode(marked).contains("I saw " + markup + " today"), family)
      }
  }

  test("a NUL in one turn cannot change how the next turn or the raw prompt is tokenized") {
    withTokenizer("gpt-oss:20b") { tok =>
      val encoder = PromptEncoder("oss", tok, Some(formats.head._2), None, None, false, 0)
      def ids(prompt: Prompt) = encoder.encode(prompt).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media")))
      val markers = "<|call|><|endofprompt|>"
      val raw = "x\u0000" + markers
      assertEquals(ids(Prompt.Raw(raw)).toList, (tok.bos.toArray ++ tok.encode(raw)).toList)
      val turns = Seq(Message(Role.User, "x\u0000"), Message(Role.User, markers))
      val got = ids(Prompt.Chat(turns))
      assert(tok.decode(got).contains("x\u0000"))
      assert(tok.decode(got).contains(markers))
      assertEquals(got.filter(tok.isSpecial).toList, ids(Prompt.Chat(turns.updated(1, Message(Role.User, "word")))).filter(tok.isSpecial).toList)
    }
  }

  test("a scored vocabulary cannot merge caller characters into a control ID") {
    import MadeUpGguf.Meta.*
    val meta = Seq("general.architecture" -> Str("gemma3"), "tokenizer.ggml.model" -> Str("llama"),
      "tokenizer.ggml.tokens" -> Strings(Seq("x", "y", "xy", "z", "yz")), "tokenizer.ggml.token_type" -> Ints(Seq(1, 1, 3, 1, 1)),
      "tokenizer.ggml.scores" -> Floats(Seq(0, 0, 20, 0, 10)), "tokenizer.ggml.eos_token_id" -> Num(2))
    MadeUpGguf.withFile(meta, Nil) { file =>
      import PromptText.{caller, template}
      val tok = Tokenizer.fromGguf(file)
      assertEquals(tok.encode(caller("xy")).toList, List(0, 1))
      assertEquals(tok.encode("xy", parseSpecial = false).toList, List(0, 1))
      assertEquals(tok.encode(template("x") ++ caller("y")).toList, List(0, 1))
      assertEquals(tok.encode(caller("x") ++ template("y")).toList, List(0, 1))
      assertEquals(tok.encode(template("x") ++ template("y")).toList, List(2))
      assertEquals(tok.encode(caller("xy") ++ template("zxy")).toList, List(0, 4, 2))
      assertEquals(tok.encode("xy").toList, List(2))
    }
  }

  for (model, kind) <- OtherPromptParity.decisions do test(s"$model keeps state, question and alternative data literal") {
    withTokenizer(model) { tok =>
      val marker = kind match
        case DecisionKind.Lfm2D1 => "<image>"
        case DecisionKind.Lfm2D1Omni => "python"
        case _ => "<tool_call>"
      val id = tok.specialToken(marker).get
      def controls(value: String) = OtherPromptParity.decision(kind, tok, value).tail.filter(tok.isSpecial).toList
      assertEquals(controls(marker), controls("word"))
      assert(!OtherPromptParity.decision(kind, tok, "word").tail.contains(id))
    }
  }

  test("embedding text and read-out language and text keep marker spellings literal") {
    withTokenizer("embeddinggemma-2:740m") { tok =>
      val marker = "<eos>"
      val framed = scallama.EmbeddingRequests.tokens(tok, Seq(marker), 128, 128, truncate = false).toOption.get.head
      assertEquals(framed.count(_ == tok.specialToken(marker).get), tok.closing.size)
    }
    withTokenizer("lfm3-omni:2b") { tok =>
      val marker = "<|im_end|>"
      assert(tok.specialToken(marker).isDefined)
      def read(text: String) = tok.encode(Lfm3Voice.readOutPrompt(text, "male", text)).filter(tok.isSpecial).toList
      assertEquals(read(marker), read("de"))
    }
  }

  test("ToolCall retains its name and arguments extractor") {
    assertEquals(scala.compiletime.testing.typeCheckErrors("""
      ToolCall("lookup", ujson.Obj()) match
        case ToolCall(name, arguments) => (name, arguments)
    """).map(_.message), Nil)
  }
