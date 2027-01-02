package scallama.tokenizer

import scallama.MadeUpGguf

/** Which splitting each name in `tokenizer.ggml.pre` gets, and that a name without one is refused. */
class PreTokenizerSuite extends munit.FunSuite:
  import MadeUpGguf.Meta.*

  // Line breaks as GPT-2 spells their byte. The merge rules join digits and line breaks wherever
  // the splitting leaves them together, and a blank (`Ġ`) and a full stop; `ab` is an entry that
  // no rule makes.
  private val words = IndexedSeq("<e>", "1", "2", "12", "Ċ", "ĊĊ", "a", "b", "ab", "Ġ", ".", "Ġ.")

  private def pieces(name: Option[String], text: String, words: Seq[String] = words, merges: Seq[String] = Seq("1 2", "Ċ Ċ", "Ġ ."),
      architecture: String = "llama"): String =
    val meta = Seq("general.architecture" -> Str(architecture), "tokenizer.ggml.model" -> Str("gpt2"), "tokenizer.ggml.tokens" -> Strings(words),
      "tokenizer.ggml.token_type" -> Ints(3 +: Seq.fill(words.length - 1)(1)), "tokenizer.ggml.merges" -> Strings(merges),
      "tokenizer.ggml.bos_token_id" -> Num(0), "tokenizer.ggml.eos_token_id" -> Num(0)) ++ name.map(n => "tokenizer.ggml.pre" -> Str(n))
    MadeUpGguf.withFile(meta, Nil)(Tokenizer.fromGguf(_).encode(text).map(words).mkString(" "))

  test("a known name of a pre-tokenizer splits digits, line breaks and whole words as its vocabulary was made for"):
    val expected = Seq(
      "12 Ċ Ċ a b Ċ Ċ 1" -> Seq("default", "gpt-2", "refact", "granite-docling", "mellum", "a.x-4.0", "trillion", "roberta-bpe", "pleias-rag"),
      "1 2 Ċ Ċ a b ĊĊ 1" -> Seq("smollm", "exaone"),
      "1 2 Ċ Ċ a b Ċ Ċ 1" -> Seq("falcon3"),
      "1 2 ĊĊ a b ĊĊ 1"  -> Seq("qwen2", "deepseek-r1-qwen", "megrez", "kormo", "f2llmv2", "qwen35"),
      "1 2 ĊĊ ab ĊĊ 1"   -> Seq("tekken", "pixtral", "qwen4"),
      "12 ĊĊ a b ĊĊ 1"   -> Seq("dbrx", "smaug-bpe", "gpt-4o", "kanana2", "flint"),
      "12 ĊĊ ab ĊĊ 1"    -> Seq("llama3", "llama-v3", "llama-bpe", "lfm2", "midm-2.0", "glm4"),
    )
    for (split, names) <- expected; name <- names do assertEquals(pieces(Some(name), "12\n\nab\n\n1"), split, name)
    assertEquals(pieces(None, "12\n\nab\n\n1"), "12 Ċ Ċ a b Ċ Ċ 1")

  test("a Mistral 3 file has Tekken's splitting, also where it calls it default or Llama's") {
    for name <- Seq(None, Some("default"), Some("llama-bpe"), Some("tekken")) do
      assertEquals(pieces(name, "12\n\nab\n\n1", architecture = "mistral3"), "1 2 ĊĊ ab ĊĊ 1", name)
  }

  test("falcon3 cuts punctuation off before the blank in front of it is taken along"):
    assertEquals(pieces(Some("falcon3"), "a ."), "a Ġ .")
    assertEquals(pieces(Some("gpt-2"), "a ."), "a Ġ.")

  // The cuts are those of the publisher's `tokenizer.json` (tiiuae/Falcon3-3B-Instruct), read with
  // Hugging Face's tokenizers 0.21.4. The last merge would join what that file keeps apart.
  test("falcon3 cuts digits off after the bytes are spelled: the second byte of ½ counts as one, an Arabic digit does not"):
    def falcon3(text: String) = pieces(Some("falcon3"), text, Seq("<e>", "Ġ", "Â", "½", "²", "ĠÂ", "Ù", "¤", "ĠÙ", "Ã", "¼", "Ã¼"), Seq("Ġ Â", "Ġ Ù", "Ã ¼"))
    assertEquals(falcon3(" ½"), "ĠÂ ½")
    assertEquals(falcon3(" ²²"), "ĠÂ ² Â ²")
    assertEquals(falcon3(" ٤"), "ĠÙ ¤")
    assertEquals(falcon3("ü"), "Ã ¼")

  test("a name whose splitting is not known is refused, by its name"):
    val thrown = intercept[IllegalArgumentException](pieces(Some("minicpm5"), "ab"))
    assert(thrown.getMessage.contains("tokenizer.ggml.pre is 'minicpm5'"), thrown.getMessage)
