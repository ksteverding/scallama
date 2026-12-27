package scallama.tokenizer

/** Accents and marks as the publisher's tokenizer treats them. The numbers are those of
  * `tokenizer.json` of sentence-transformers/all-MiniLM-L6-v2 (the vocabulary of BERT base,
  * uncased), read with Hugging Face's tokenizers 0.21.4.
  */
class WordPieceSuite extends munit.FunSuite:
  private val index = Map("[UNK]" -> 100,
    "▁ᄒ" -> 1469, "ᅡ" -> 30006, "ᆫ" -> 30021, "ᄀ" -> 29991, "ᅮ" -> 30014, "ᆨ" -> 30020, "ᄋ" -> 29999, "ᅥ" -> 30008,
    "▁ह" -> 1339, "ि" -> 29877, "न" -> 29863, "द" -> 29861, "ी" -> 29878, "▁क" -> 1315,
    "▁ে" -> 1381, "া" -> 29914, "▁a" -> 1037, "▁ab" -> 11113, "▁か" -> 1651, "▁an" -> 2019)

  private def ids(text: String) = WordPiece(100, lowercase = true, stripAccents = true)(text, index.get, 4).toList

  test("a syllable of Hangul keeps all the letters it is made of"):
    assertEquals(ids("한국어"), List(1469, 30006, 30021, 29991, 30014, 30020, 29999, 30008))

  test("a vowel sign that takes room of its own stays, alone or out of a composed one"):
    assertEquals(ids("हिन्दी"), List(1339, 29877, 29863, 29861, 29878))
    assertEquals(ids("की"), List(1315, 29878))
    assertEquals(ids("\u09cb"), List(1381, 29914))

  test("only marks without a width of their own go: accents, a nukta, a voicing mark"):
    assertEquals(ids("ấn"), List(2019))
    assertEquals(ids("क़"), List(1315))
    assertEquals(ids("が"), List(1651))
    assertEquals(ids("a\u20ddb"), List(100))
