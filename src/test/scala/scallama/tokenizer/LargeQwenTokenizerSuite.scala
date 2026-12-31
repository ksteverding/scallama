package scallama.tokenizer

import scallama.MadeUpGguf

class LargeQwenTokenizerSuite extends munit.FunSuite:
  test("a byte-level vocabulary that requests NFC joins a decomposed accent before splitting words") {
    import MadeUpGguf.Meta.*
    val key = "tokenizer.ggml.normalizer.nfc"
    val metadata = Seq("tokenizer.ggml.model" -> Str("gpt2"), "tokenizer.ggml.pre" -> Str("qwen35"),
      "tokenizer.ggml.tokens" -> Strings(Seq("<e>", "e", "Ã", "©", "Ã©", "Ì", "ģ", "Ìģ")),
      "tokenizer.ggml.token_type" -> Ints(3 +: Seq.fill(7)(1)), "tokenizer.ggml.merges" -> Strings(Seq("Ã ©", "Ì ģ")),
      "tokenizer.ggml.eos_token_id" -> Num(0))
    def read(nfc: Option[Boolean]) = MadeUpGguf.withFile(metadata ++ nfc.map(v => key -> Bool(v)), Nil)(Tokenizer.fromGguf)
    for setting <- Seq(None, Some(false)) do assertEquals(read(setting).encode("e\u0301").toSeq, Seq(1, 7))
    val flash = metadata ++ Seq("general.architecture" -> Str("qwen4exp"),
      "tokenizer.chat_template" -> Str("resolved_reasoning_effort <think>\\n\\n</think>\\n\\n"))
    def encoded(off: Boolean) = MadeUpGguf.withFile(flash ++ Option.when(off)(key -> Bool(false)), Nil) { file =>
      Tokenizer.fromGguf(file).encode("e\u0301").toSeq
    }
    assertEquals(encoded(off = false), Seq(4))
    assertEquals(encoded(off = true), Seq(1, 7))
    val tokenizer = read(Some(true))
    assertEquals(tokenizer.encode("é").toSeq, Seq(4))
    assertEquals(tokenizer.encode("e\u0301").toSeq, Seq(4))
    assertEquals(tokenizer.encode("e\u0301<e>é").toSeq, Seq(4, 0, 4))
  }
