package scallama.tokenizer

import scala.util.Using
import scallama.{MadeUpGguf, Prompt, PromptEncoder}
import scallama.MadeUpGguf.Meta
import scallama.gguf.GgufFile
import scallama.tokenizer.templates.Lfm2MoeTemplate

class Lfm2MoeTemplateSuite extends munit.FunSuite:
  private val marks = Set("<|startoftext|>", "<|im_start|>", "<|im_end|>")
  private val history = "{{- '<think>' + thinking + '</think>' -}}"
  private def generation(body: String) = "{%- if add_generation_prompt -%}" + body + "{%- endif -%}"
  private val bare = generation("{{ '<|im_start|>assistant\\n' }}")
  private val opened = generation("{{ '<|im_start|>assistant\\n<think>' }}")
  private val formats = Seq(bare -> false, opened -> true)

  private def selected(source: String): ChatTemplate =
    ChatTemplate.select("lfm2moe", marks, Some(source)).getOrElse(fail(source))

  test("only the assistant opening of the generation block decides who writes the think tag"):
    val separate = generation("""{{- "<|im_start|>assistant\n" -}}{{- "<think>" -}}""")
    for (source, opens) <- formats ++ Seq(separate -> true) do
      val own = history + source + "{# <think> in history #}"
      assertEquals(ChatTemplate.found("lfm2moe", marks, Some(own)), ChatFormat.OfFamily, own)
      val format = selected(own)
      assert(format.alwaysThinks)
      assertEquals(format.startsInReasoning(true), opens, own)
      assertEquals(format.startsInReasoning(false), opens, own)
      assertEquals(format.toolSyntax.flatMap(_.markers), Some(Markers("<|tool_call_start|>", "<|tool_call_end|>")))

  test("an unknown reasoning prompt cannot fall back to ordinary ChatML"):
    val closed = generation("{{ '<|im_start|>assistant\\n<think></think>' }}")
    for source <- Seq(None, Some(history), Some(closed), Some(generation(history))) do
      assertEquals(ChatTemplate.select("lfm2moe", marks, source), None, source)
      assertEquals(ChatTemplate.found("lfm2moe", marks, source), ChatFormat.Unknown, source)

  test("whitespace inside a quoted opening belongs to the prompt"):
    val extra = generation("{{ '<|im_start|>assistant\\n<think>\\n' }}")
    assertEquals(ChatTemplate.select("lfm2moe", marks, Some(extra)), None)

  test("Jinja trimming between two literals leaves the assistant opening intact"):
    val split = generation("{{- '<|im_start|>assistant\\n' -}}\n  {{- '<think>' -}}")
    assertEquals(selected(split), ChatTemplate.Lfm2Moe)

  test("only a missing template uses an unambiguous size or name from the GGUF"):
    for (label, format) <- Seq("32x959M" -> ChatTemplate.Lfm2MoeBare, "LFM2.5-8B-A1B" -> ChatTemplate.Lfm2MoeBare,
        "24B" -> ChatTemplate.Lfm2Moe, "LFM2.5-24B-A2B" -> ChatTemplate.Lfm2Moe) do
      assertEquals(ChatTemplate.select("lfm2moe", marks, None, Seq(label)), Some(format))
      assertEquals(ChatTemplate.found("lfm2moe", marks, None, Seq(label)), ChatFormat.OfFamily)
      assertEquals(ChatTemplate.select("lfm2moe", marks, Some(history), Seq(label)), None)
    for labels <- Seq(Seq("28B"), Seq("0.8B"), Seq("32x959M", "24B")) do
      assertEquals(ChatTemplate.select("lfm2moe", marks, None, labels), None)
      assertEquals(ChatTemplate.found("lfm2moe", marks, None, labels), ChatFormat.Unknown)

  test("a file without a template, a size label and a name is the 8B if it has the shape of the 8B"):
    def labels(more: (String, Meta)*) = MadeUpGguf.withFile(("general.architecture" -> Meta.Str("lfm2moe")) +: more, Nil)(Lfm2MoeTemplate.labels)
    def shape(layers: Int, experts: Int) = Seq("lfm2moe.block_count" -> Meta.Num(layers), "lfm2moe.expert_count" -> Meta.Num(experts))
    val store = labels(shape(24, 32)*)
    assertEquals(ChatTemplate.select("lfm2moe", marks, None, store), Some(ChatTemplate.Lfm2MoeBare))
    for (layers, experts) <- Seq((40, 64), (24, 64), (23, 32)) do
      assertEquals(ChatTemplate.select("lfm2moe", marks, None, labels(shape(layers, experts)*)), None)
    // A file of another family may carry anything under these keys: they are not read there.
    val stray = Seq("general.architecture" -> Meta.Str("qwen3"), "lfm2moe.block_count" -> Meta.Unsigned(1L << 31))
    assertEquals(MadeUpGguf.withFile(stray, Nil)(Lfm2MoeTemplate.labels), Nil)
    // What the file says about itself comes first.
    assertEquals(labels(shape(24, 32) :+ ("general.name" -> Meta.Str("Mine"))*), Seq("Mine"))

  private val messages = Seq(
    Message(Role.System, ""),
    Message(Role.Developer, "Be brief."),
    Message(Role.User, "Hi"),
    Message(Role.Assistant, "<think>greeting</think> Hello"),
    Message(Role.Assistant, "Bye", reasoning = Some("farewell")),
    Message(Role.User, "Why?"),
    Message(Role.Assistant, "I left.", reasoning = Some("now")),
    Message(Role.Assistant, "Sorry.", reasoning = Some("")),
  )
  private val expected =
    "<|startoftext|><|im_start|>system\nBe brief.<|im_end|>\n" +
      "<|im_start|>user\nHi<|im_end|>\n" +
      "<|im_start|>assistant\nHello<|im_end|>\n" +
      "<|im_start|>assistant\nBye<|im_end|>\n" +
      "<|im_start|>user\nWhy?<|im_end|>\n" +
      "<|im_start|>assistant\n<think>now</think>I left.<|im_end|>\n" +
      "<|im_start|>assistant\nSorry.<|im_end|>\n" +
      "<|im_start|>assistant\n"

  test("both forms keep only nonempty reasoning after the last user turn"):
    for (source, opens) <- formats; think <- Seq(false, true) do
      val format = selected(source)
      assertEquals(format.render(messages, think), expected + (if opens then "<think>" else ""))
      val reader = ResponseReader(format, think, Nil)
      val text = (if opens then "" else "<think>") + "now</think>later"
      val parts = text.grouped(2).flatMap(reader.feed(_)).toList ++ reader.finish()
      assertEquals(parts.collect { case ResponseEvent.Reasoning(value) => value }.mkString, "now")
      assertEquals(parts.collect { case ResponseEvent.Content(value) => value }.mkString, "later")

  private def ids(encoder: PromptEncoder, prompt: Prompt): List[Int] =
    val encoded = encoder.encode(prompt).fold(problem => fail(problem.message), identity)
    encoded.inputs.toList.map(_.fold(identity)((_, _) => fail("unexpected media row")))

  test("the lfm2 tokenizer and the chat template write one start token between them"):
    // Made-up IDs. The controls occupy 0 to 4, letters 5 to 30 and the newline 31.
    val controls = Seq("<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
    val metadata = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.pre" -> Meta.Str("lfm2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(controls ++ "abcdefghijklmnopqrstuvwxyz\u010a".map(_.toString)),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(5)(3) ++ Seq.fill(27)(1)),
      "tokenizer.ggml.merges" -> Meta.Strings(Nil),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(2),
    )
    MadeUpGguf.withFile(metadata, Nil) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      val chat = Prompt.Chat(Seq(Message(Role.User, "hi")))
      val turn = List(0, 1, 25, 23, 9, 22, 31, 12, 13, 2, 31, 1, 5, 23, 23, 13, 23, 24, 5, 18, 24, 31)
      for (source, opens) <- formats do
        val encoder = PromptEncoder("lfm2.5", tokenizer, Some(selected(source)), None, None, false, 0)
        assertEquals(ids(encoder, chat), if opens then turn :+ 3 else turn)
        assertEquals(ids(encoder, Prompt.Raw("hi")), List(0, 12, 13))
    }

  // The file supplies its vocabulary and chat template. The expected chat text is written
  // out above, so this checks the GGUF path independently of rendering it for display.
  for size <- Seq("8b", "24b") do
    test(s"lfm2.5:$size selects its own assistant opening and encodes a history with one BOS"):
      val path = Lfm2MoeFiles.resolve(size)
      assume(path.nonEmpty, s"requires target/lfm2.5-$size.gguf")
      Using.resource(GgufFile.open(path.get)) { file =>
        val tokenizer = Tokenizer.fromGguf(file)
        val labels = Seq("general.size_label", "general.name").flatMap(file.get[String](_))
        val format = ChatTemplate.select(file[String]("general.architecture"), tokenizer.specialToken(_).isDefined,
          file.get[String]("tokenizer.chat_template"), labels)
        assertEquals(format, Some(if size == "24b" then ChatTemplate.Lfm2Moe else ChatTemplate.Lfm2MoeBare))
        val encoder = PromptEncoder(s"lfm2.5:$size", tokenizer, format, None, None, false, 0)
        val turns = messages.updated(3, Message(Role.Assistant, "Hello", reasoning = Some("greeting")))
        val want = expected + (if size == "24b" then "<think>" else "")
        val actual = ids(encoder, Prompt.Chat(turns))
        assertEquals(actual, tokenizer.encode(want).toList)
        assertEquals(actual.count(_ == tokenizer.specialToken("<|startoftext|>").get), 1)
        if size == "8b" then
          assertEquals(ids(encoder, Prompt.Raw("The capital of France is")), List(124894, 597, 5205, 302, 3980, 355))
      }
