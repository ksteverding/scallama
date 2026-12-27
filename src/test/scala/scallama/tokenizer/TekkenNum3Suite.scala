package scallama.tokenizer

import scallama.MadeUpGguf

class TekkenNum3Suite extends munit.FunSuite:
  import MadeUpGguf.Meta.*

  // IDs from NemoChonk Nano Preview's tekken.json (v15), with GPT-2 byte spellings.
  // The only merge is for the two zeros in the mixed-script number below.
  private val entries = Map(
    1 -> "<s>", 2 -> "</s>", 1032 -> "Ġ", 1046 -> ".", 1048 -> "0", 1049 -> "1", 1067 -> "C",
    1132 -> "Ħ", 1135 -> "ĩ", 1144 -> "Ĳ", 1240 -> "ð",
    1266 -> "ĊĊ", 1372 -> "00", 1419 -> "ab", 1585 -> "10", 1860 -> "000", 1885 -> "ĠÃ©", 2270 -> "100",
  )
  private val words = Vector.tabulate(entries.keys.max + 1)(entries.getOrElse(_, ""))
  private lazy val tokenizer = MadeUpGguf.withFile(Seq(
    "tokenizer.ggml.model" -> Str("gpt2"), "tokenizer.ggml.pre" -> Str("tekken-num3"),
    "tokenizer.ggml.merges" -> Strings(Seq("0 0")),
    "tokenizer.ggml.tokens" -> Strings(words), "tokenizer.ggml.token_type" -> Ints(words.indices.map(i => if i < 3 then 3 else 1)),
    "tokenizer.ggml.bos_token_id" -> Num(1), "tokenizer.ggml.eos_token_id" -> Num(2),
  ), Nil)(Tokenizer.fromGguf)

  test("NemoChonk keeps Tekken's cased words and counts groups of three from the right"):
    val text = "abC1000000 é 10000.100100\n\n"
    val ids = Seq(1419, 1067, 1049, 1860, 1860, 1885, 1032, 1585, 1860, 1046, 2270, 2270, 1266)
    assertEquals(tokenizer.encode(text).toSeq, ids)
    assertEquals(tokenizer.decode(ids), text)
    assertEquals(tokenizer.bos, Some(1))
    assert(Tokenizer.splits("gpt2", "tekken-num3"))

  test("Aegean number one counts as one Unicode number in the last group"):
    val text = "100𐄇"
    val ids = Seq(1049, 1372, 1240, 1144, 1132, 1135)
    assertEquals(tokenizer.encode(text).toSeq, ids)
    assertEquals(tokenizer.decode(ids), text)

  test("a long number starts with its short group"):
    val ids = tokenizer.encode("10" + "000" * 10000)
    assertEquals(ids.length, 10001)
    assertEquals(ids.head, 1585)
    assert(ids.tail.forall(_ == 1860))
