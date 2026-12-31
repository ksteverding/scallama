package scallama.tokenizer

import scallama.MadeUpGguf

/** Vocabularies whose conversion gave every token the same score. */
class LostScoresSuite extends munit.FunSuite:
  import MadeUpGguf.Meta.*

  private val tokens = Seq("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "▁", "i", "a", "▁i", "ia")

  private def read(controls: Boolean, scores: Int => Float): Tokenizer =
    val marks = if controls then 5 else 3
    val meta = Seq(
      "general.architecture" -> Str("llama"),
      "tokenizer.ggml.model" -> Str("llama"),
      "tokenizer.ggml.tokens" -> Strings(tokens),
      "tokenizer.ggml.token_type" -> Ints(tokens.indices.map(i => if i < marks then 3 else 1)),
      "tokenizer.ggml.scores" -> Floats(tokens.indices.map(scores)),
      "tokenizer.ggml.bos_token_id" -> Num(1),
      "tokenizer.ggml.eos_token_id" -> Num(2))
    MadeUpGguf.withFile(meta, Nil)(Tokenizer.fromGguf)

  test("a vocabulary that lost its scores and the marks of its chat format is refused"):
    val refused = intercept[IllegalArgumentException](read(controls = false, _ => -1000f))
    assert(refused.getMessage.contains("tokenizer.ggml.scores"), refused.getMessage)
    assert(refused.getMessage.contains("take another file"), refused.getMessage)

  test("with its marks a vocabulary of equal scores is read, and joins the leftmost pair"):
    val equal = read(controls = true, _ => -1000f)
    assertEquals(equal.specialToken("[INST]"), Some(3))
    assertEquals(equal.encode("ia").toList, List(8, 7))

  test("with its scores a vocabulary is read, whatever the marks are"):
    assertEquals(read(controls = false, i => if tokens(i) == "ia" then 0f else -i.toFloat).encode("ia").toList, List(5, 9))
