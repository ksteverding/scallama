package scallama.tokenizer

import scallama.MadeUpGguf
import scallama.gguf.GgufError

class TokenTypesSuite extends munit.FunSuite:
  import MadeUpGguf.Meta.*

  private val key = "tokenizer.ggml.token_type"
  private val words = Seq("<s>", "<unk>", "a", "b")
  private val types = Seq(3, 2, 1, 1)

  private def metadata(model: String, kinds: Seq[Int], tokens: Seq[String] = words) = Seq(
    "tokenizer.ggml.model" -> Str(model),
    "tokenizer.ggml.tokens" -> Strings(tokens),
    key -> Ints(kinds),
    "tokenizer.ggml.scores" -> Floats(Seq.fill(tokens.length)(0f)),
    "tokenizer.ggml.add_space_prefix" -> Bool(false),
    "tokenizer.ggml.bos_token_id" -> Num(0),
    "tokenizer.ggml.eos_token_id" -> Num(0),
    "tokenizer.ggml.unknown_token_id" -> Num(1),
  )

  private def load(model: String, kinds: Seq[Int], tokens: Seq[String] = words): Tokenizer =
    MadeUpGguf.withFile(metadata(model, kinds, tokens), Nil)(Tokenizer.fromGguf)

  for model <- Seq("gpt2", "bert", "gemma4", "t5", "llama") do
    test(s"$model needs a type for every token"):
      val error = intercept[IllegalArgumentException](load(model, types.init))
      for part <- Seq(key, "3", "4") do assert(error.getMessage.contains(part), error.getMessage)

    test(s"$model ignores types past the last token"):
      val tok = load(model, types :+ 4)
      assertEquals(tok.vocabSize, words.length)
      assertEquals(tok.entry("b"), Some(3))
      assert(!tok.isSpecial(3))

  test("a unigram vocabulary needs a normal token to score unknown characters"):
    val error = intercept[IllegalArgumentException](load("t5", Seq(3, 2, 4, 4, 1)))
    for part <- Seq(key, "1") do assert(error.getMessage.contains(part), error.getMessage)

  test("entries of unfamiliar types still encode and decode as ordinary text"):
    val tok = load("gpt2", Seq(3, 2, -1, 99))
    assertEquals(tok.encode("ab").toList, List(2, 3))
    assertEquals(tok.decode(List(2, 3), skipSpecial = true), "ab")

  test("a missing list of types or token texts is reported by its key"):
    for missing <- Seq(key, "tokenizer.ggml.tokens") do
      val entries = metadata("gpt2", types).filterNot(_._1 == missing)
      val error = intercept[GgufError](MadeUpGguf.withFile(entries, Nil)(Tokenizer.fromGguf))
      assert(error.getMessage.contains(missing), error.getMessage)

  test("repeated ordinary text uses the last ID in GPT-2 and the first in SentencePiece"):
    val repeated = Seq("<s>", "<unk>", "a", "a")
    assertEquals(load("gpt2", types, repeated).encode("a").toList, List(3))
    assertEquals(load("llama", types, repeated).encode("a").toList, List(2))

  test("a repeated control uses its last ID and leaves the ordinary spelling available"):
    val tok = load("gpt2", Seq(3, 3, 1, 1), Seq("a", "a", "a", "b"))
    assertEquals(tok.encode("a").toList, List(1))
    assertEquals(tok.encode("a", parseSpecial = false).toList, List(2))

  test("a repeated byte token uses its last ID, for every byte"):
    val bytes = (0 until 256).map(i => f"<0x$i%02X>")
    val tok = load("llama", types.take(2) ++ Seq.fill(512)(6), words.take(2) ++ bytes ++ bytes)
    assertEquals(tok.encode("aé").toList, List('a'.toInt, 0xC3, 0xA9).map(2 + 256 + _))
