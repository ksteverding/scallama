package scallama.tokenizer

import java.io.ByteArrayOutputStream
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.UTF_8
import scala.annotation.tailrec

/** SentencePiece serializes its normalization rules as a little-endian double-array trie of
  * UTF-8 prefixes, followed by NUL-terminated replacement strings. A match can consume or
  * produce several code points, including an empty replacement.
  */
private[tokenizer] final class CharsMap(data: Array[Byte]):
  private val bytes = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
  require(data.length >= 4, "short SentencePiece charsmap")
  private val size = bytes.getInt(0)
  require(size >= 4 && size <= data.length - 4 && size % 4 == 0, "invalid SentencePiece trie size")
  private val strings = 4 + size

  private def unit(index: Int): Int =
    require(index >= 0 && index < size / 4, "invalid SentencePiece trie offset")
    bytes.getInt(4 + 4 * index)
  private def offset(bits: Int) = (bits >>> 10) << (if (bits & 512) != 0 then 8 else 0)
  private val root = offset(unit(0))

  def apply(text: String): String =
    val input = text.getBytes(UTF_8)
    val out = new ByteArrayOutputStream(input.length)

    @tailrec def matchPrefix(at: Int, base: Int, end: Int, value: Int): (Int, Int) =
      if at == input.length || input(at) == 0 then (end, value)
      else
        val label = input(at) & 255
        val child = base ^ label
        val bits = unit(child)
        if (bits & 0x800000ff) != label then (end, value)
        else
          val next = child ^ offset(bits)
          if (bits & 256) != 0 then matchPrefix(at + 1, next, at + 1, unit(next) & Int.MaxValue)
          else matchPrefix(at + 1, next, end, value)

    @tailrec def append(at: Int): Unit =
      if at < input.length then
        val (end, replacement) = matchPrefix(at, root, at, 0)
        if end > at then
          require(replacement < data.length - strings, "invalid SentencePiece replacement")
          val start = strings + replacement
          val zero = data.indexOf(0.toByte, start)
          require(zero >= start, "unterminated SentencePiece replacement")
          out.write(data, start, zero - start)
          append(end)
        else
          val first = input(at) & 255
          val length = if first < 128 then 1 else if first < 224 then 2 else if first < 240 then 3 else 4
          out.write(input, at, length)
          append(at + length)
    append(0)
    out.toString(UTF_8)
