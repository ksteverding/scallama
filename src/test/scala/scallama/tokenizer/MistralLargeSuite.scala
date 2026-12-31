package scallama.tokenizer

import scallama.{Fixtures, MadeUpGguf, Prompt, PromptEncoder}

class MistralLargeSuite extends munit.FunSuite:
  import Fixtures.ok
  import MadeUpGguf.Meta.*

  // Keep the V7 control IDs. The small vocabulary gives Hi and ▁Hi distinct IDs, 8 and 9.
  private val tokens = Seq("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "▁", "H", "i", "Hi", "▁Hi",
    "X", "▁X", "Y", "▁Y", "\n", "▁H", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]")

  private def encoder(automatic: Boolean): PromptEncoder =
    val meta = Seq(
      "general.architecture" -> Str("llama"),
      "tokenizer.ggml.model" -> Str("llama"),
      "tokenizer.ggml.tokens" -> Strings(tokens),
      "tokenizer.ggml.token_type" -> Ints(tokens.indices.map(i => if i <= 4 || i >= 16 then 3 else 1)),
      "tokenizer.ggml.scores" -> Floats(tokens.indices.map(i => -i.toFloat)),
      "tokenizer.ggml.bos_token_id" -> Num(1),
      "tokenizer.ggml.eos_token_id" -> Num(2),
      "tokenizer.ggml.add_bos_token" -> Bool(true),
      "tokenizer.ggml.add_space_prefix" -> Bool(automatic),
      "tokenizer.chat_template" -> Str("[SYSTEM_PROMPT] {{ system }}[/SYSTEM_PROMPT][INST] {{ user }}[/INST] {{ assistant }}"),
    )
    MadeUpGguf.withFile(meta, Nil) { file =>
      val tok = Tokenizer.fromGguf(file)
      val format = ChatTemplate.select(file[String]("general.architecture"), tok.specialToken(_).isDefined, file.get[String]("tokenizer.chat_template")).map(_.writtenFor(tok))
      PromptEncoder("Mistral Large", tok, format, None, None, false, 0)
    }

  private def ids(enc: PromptEncoder, prompt: Prompt): List[Int] =
    enc.encode(prompt).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row"))).toList

  for automatic <- Seq(false, true) do
    test(s"V7 puts one space before each nonempty turn with add_space_prefix=$automatic"):
      val enc = encoder(automatic)
      val turns = Seq(Message(Role.System, "X"), Message(Role.User, "Hi"), Message(Role.Assistant, "Y"),
        Message(Role.User, "Hi"), Message(Role.Assistant, "Hi"))
      assertEquals(ids(enc, Prompt.Chat(turns)), List(1, 16, 11, 17, 3, 9, 4, 13, 2, 3, 9, 4, 9))

    test(s"V7 keeps caller spaces and prefixes adjacent user messages only once with add_space_prefix=$automatic"):
      val turns = Seq(Message(Role.User, " Hi"), Message(Role.User, "X"))
      assertEquals(ids(encoder(automatic), Prompt.Chat(turns)), List(1, 3, 5, 9, 14, 14, 10, 4))

    test(s"empty V7 bodies need no space with add_space_prefix=$automatic"):
      val turns = Seq(Message(Role.System, ""), Message(Role.User, ""), Message(Role.Assistant, ""))
      assertEquals(ids(encoder(automatic), Prompt.Chat(turns)), List(1, 16, 17, 3, 4))

  test("raw text follows the SentencePiece prefix flag"):
    assertEquals(ids(encoder(false), Prompt.Raw("Hi")), List(1, 8))
    assertEquals(ids(encoder(true), Prompt.Raw("Hi")), List(1, 9))
