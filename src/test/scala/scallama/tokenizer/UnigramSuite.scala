package scallama.tokenizer

import java.nio.{ByteBuffer, ByteOrder}

class UnigramSuite extends munit.FunSuite:
  test("unigram maximizes the complete path including space, with one ID for consecutive unknowns") {
    val vocab = Vector("▁", "a", "b", "c", "ab", "bc", "▁x", "x", "<unk>")
    val scores = IArray(-0.1f, -1f, -2f, -8f, -2f, -1f, -1f, -1f, 0f)
    val index = vocab.zipWithIndex.toMap
    val tokenizer = Unigram(scores, 8, -18, prefix = true, mergeSpaces = true, identity)
    def ids(s: String) = tokenizer(s, index.get, 5).toList
    assertEquals(ids(" abc   x "), List(0, 1, 5, 6))
    assertEquals(ids("🐙🐬x"), List(0, 8, 7))
    assertEquals(ids("   "), Nil)
    val bare = Unigram(scores, 8, -18, prefix = false, mergeSpaces = false, identity)
    assertEquals(bare("x", index.get, 5).toList, List(7))
    val merged = Unigram(scores, 8, -18, prefix = false, mergeSpaces = true, identity)
    assertEquals(merged("x   x", index.get, 5).toList, List(6, 6))
  }

  test("SentencePiece charsmap consumes the longest UTF-8 prefix and permits a deletion") {
    val units = new Array[Int](256)
    val first = 1 ^ 'x'.toInt
    val second = 12 ^ 'y'.toInt
    units(0) = 1 << 10
    units(first) = ((first ^ 12) << 10) | 256 | 'x'.toInt
    units(12) = Int.MinValue
    units(second) = ((second ^ 13) << 10) | 256 | 'y'.toInt
    units(13) = Int.MinValue | 3
    val bytes = ByteBuffer.allocate(4 + units.length * 4 + 4).order(ByteOrder.LITTLE_ENDIAN)
    bytes.putInt(units.length * 4)
    units.foreach(bytes.putInt)
    bytes.put(Array[Byte]('u', 'v', 0, 0))
    val table = CharsMap(bytes.array)
    assertEquals(table("😀x/xy/x"), "😀uv//uv")
    intercept[IllegalArgumentException](CharsMap(Array(0, 0, 0, 0)))
  }
