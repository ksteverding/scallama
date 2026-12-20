package scallama

import scallama.gguf.GgufFile
import scallama.model.{Input, ModelStore}
import scallama.tokenizer.{ChatTemplate, Message, Role, Tokenizer, templates}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.{ISO_8859_1, UTF_8}
import java.nio.file.Files
import scala.util.Using

class TekkenSuite extends munit.FunSuite:
  test("Tekken takes whole pieces from the vocabulary and splits on case and individual digits") {
    // Include tokens spanning forbidden boundaries so the split is observable even if a
    // real vocabulary learned from these boundaries would give the same IDs anyway.
    val entries = Seq("<s>", "</s>", "(x", "foo", "BAR", "fooBAR", "é", "Ωz", "éΩz", "1", "2", "12", "a̧", "ǲa", "a̧ǲa")
    val tokenizer = tinyTekken(entries)
    def check(input: String, pieces: String*): Unit =
      assertEquals(tokenizer.encode(input).toSeq, pieces.map(entries.indexOf(_)), clues(input))
    check("(x", "(x")
    check("fooBAR12", "foo", "BAR", "1", "2")
    check("éΩz", "é", "Ωz")
    check("a̧ǲa", "a̧", "ǲa")
    assertEquals(tokenizer.bos, Some(0))
  }

  /** Vocabulary-only GGUF with no merges or explicit BOS policy. The fixture uses only
    * printable GPT-2 bytes, so each UTF-8 byte is stored as its Latin-1 character.
    */
  private def tinyTekken(entries: Seq[String]): Tokenizer =
    val buf = ByteBuffer.allocate(2048).order(ByteOrder.LITTLE_ENDIAN)
    def string(value: String): Unit =
      val bytes = value.getBytes(UTF_8)
      buf.putLong(bytes.length).put(bytes): Unit
    def field(name: String, kind: Int): Unit =
      string(s"tokenizer.ggml.$name")
      buf.putInt(kind): Unit
    buf.put("GGUF".getBytes(UTF_8)).putInt(3).putLong(0).putLong(6)
    field("model", 8)
    string("gpt2")
    field("pre", 8)
    string("tekken")
    field("tokens", 9)
    buf.putInt(8).putLong(entries.size)
    entries.foreach(s => string(String(s.getBytes(UTF_8), ISO_8859_1)))
    field("token_type", 9)
    buf.putInt(5).putLong(entries.size)
    entries.indices.foreach(i => buf.putInt(if i < 2 then 3 else 1))
    field("bos_token_id", 4)
    buf.putInt(0)
    field("eos_token_id", 4)
    buf.putInt(1)
    val path = Files.createTempFile("tekken-vocab-", ".gguf")
    try
      Files.write(path, buf.array().take(buf.position()))
      Using.resource(GgufFile.open(path))(Tokenizer.fromGguf)
    finally Files.delete(path)

  test("NeMo preserves each turn verbatim and puts a stated system message into the final user turn") {
    val nemo = templates.Mistral(templates.Mistral.Generation.V3)
    val system = Message(Role.System, " \tRules\n")
    val user = Message(Role.User, "  Hi\n")
    val answer = Message(Role.Assistant, " literal </think>\t")
    // Equal user messages in two positions distinguish the final occurrence from the first.
    val history = Seq(system, user, answer, user)
    val first = "[INST]  Hi\n[/INST] literal </think>\t</s>"
    assertEquals(nemo.render(history, thinking = false), first + "[INST] \tRules\n\n\n  Hi\n[/INST]")
    assertEquals(nemo.render(history.tail, thinking = false), first + "[INST]  Hi\n[/INST]")
    assertEquals(nemo.render(history.dropRight(1), thinking = false), "[INST] \tRules\n\n\n  Hi\n[/INST] literal </think>\t") // a last answer is one to go on with
    assertEquals(nemo.render(Seq(Message(Role.System, ""), user), thinking = false), "[INST]  Hi\n[/INST]") // an empty system text says nothing
  }

  test("Mistral NeMo raw and chat prompt IDs match the reference vocabulary") {
    // SCALLAMA_TEST_NEMO names another file; else Ollama's copy, else the one the validation
    // library keeps (docs/model-validation.md).
    val cached = java.nio.file.Path.of(sys.env.getOrElse("XDG_CACHE_HOME", s"${sys.props("user.home")}/.cache"), "scallama", "models", "Mistral-Nemo-Instruct-2407-Q4_0.gguf")
    val path = sys.env.get("SCALLAMA_TEST_NEMO").map(ModelStore.resolve)
      .getOrElse(ModelStore.resolve("mistral-nemo:12b").orElse(ModelStore.resolve(cached.toString)))
    assume(path.isRight || sys.env.contains("SCALLAMA_TEST_NEMO"), "no local Mistral NeMo model")
    Using.resource(GgufFile.open(path.fold(fail(_), identity))) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      // Raw IDs from the publisher's Tekken vocabulary and llama.cpp on the NeMo Instruct 2407 GGUF.
      val code = "def café(x):\n    return x + 42"
      val codeIds = Seq(3149, 35858, 4790, 3640, 1293, 1850, 2460, 1867, 1032, 1052, 1050)
      val raw = Seq(
        "(x" -> Seq(4790),
        "):\n" -> Seq(3640),
        code -> codeIds,
        "camelCase HTTPServer iPhone42" -> Seq(32587, 1299, 11139, 23733, 11473, 1623, 16742, 1052, 1050),
        "café 日本語 e\u0301 🙂" -> Seq(3173, 1102, 1337, 30367, 15199, 1324, 1204, 1129, 119685, 1153, 1130),
      )
      raw.foreach { (text, ids) =>
        assertEquals(tokenizer.encode(text).toSeq, ids, clues(text))
        assertEquals(tokenizer.decode(ids), text)
      }
      val own = file[String]("tokenizer.chat_template")
      val template = ChatTemplate.select(file[String]("general.architecture"), tokenizer.specialToken(_).isDefined, Some(own))
      // The chat IDs are those of Mistral's tokenizer library (mistral-common 1.13.1, tekken_240718):
      // no space of the template's beside a tag, where the file's own template writes one.
      assertEquals(template, Some(templates.Mistral(templates.Mistral.Generation.V3)))
      val encoder = PromptEncoder("NeMo", tokenizer, template, None, None, stableHistory = false, videoRoom = 0)
      val chat = Prompt.Chat(Seq(Message(Role.System, "Answer briefly."), Message(Role.User, "What is 2 + 2? Reply with one number.")))
      val chatIds = Seq(1, 3, 31106, 27457, 1338, 7493, 1395, 1032, 1050, 1867, 1032, 1050, 1063, 124963, 1454, 1925, 2782, 1046, 4)
      val system = Message(Role.System, "Answer briefly.")
      val turns = Seq(Message(Role.User, "First?"), Message(Role.Assistant, "Yes."), Message(Role.User, "Second?"))
      val prompts = Seq(
        Prompt.Raw(code) -> (1 +: codeIds),
        chat -> chatIds,
        Prompt.Chat(system +: turns) -> Seq(1, 3, 10107, 1063, 4, 16860, 1046, 2, 3, 31106, 27457, 1338, 14859, 1063, 4),
        Prompt.Chat(turns) -> Seq(1, 3, 10107, 1063, 4, 16860, 1046, 2, 3, 14859, 1063, 4),
        Prompt.Chat(Seq(Message(Role.User, "  Hi\n"))) -> Seq(1, 3, 1032, 24665, 1010, 4),
      )
      for (prompt, ids) <- prompts do
        val encoded = encoder.encode(prompt).fold(err => fail(err.message), identity)
        assertEquals(encoded.inputs.toSeq, ids.map(Input.token), clues(prompt))

      // The format follows the vocabulary's control tokens, whatever template the file carries.
      for other <- Seq(own.replace("loop.last", "loop.first"), own.replace("'[INST] '", "'[INST]'"), "") do
        assertEquals(ChatTemplate.select("llama", tokenizer.specialToken(_).isDefined, Some(other)), template)
    }
  }
