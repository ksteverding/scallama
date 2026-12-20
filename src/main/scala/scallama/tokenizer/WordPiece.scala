package scallama.tokenizer

import java.text.Normalizer
import scala.annotation.tailrec

/** GGUF WordPiece marks the start of a word with ▁ and leaves continuations bare. */
private[tokenizer] final class WordPiece(unknown: Int, lowercase: Boolean, stripAccents: Boolean) extends PieceTokenizer:
  private def pieces(word: String, lookup: String => Option[Int], longest: Int): List[Int] =
    @tailrec def consume(from: Int, reversed: List[Int]): List[Int] =
      if from == word.length then reversed.reverse
      else
        val ends = (from + (word.length - from).min(longest)) until from by -1
        ends.iterator.map(end => end -> lookup(word.substring(from, end))).collectFirst { case (end, Some(id)) => end -> id } match
          case Some((end, id)) => consume(end, id :: reversed)
          case None            => List(unknown)
    consume(0, Nil)

  def apply(text: String, lookup: String => Option[Int], longest: Int): Iterator[Int] =
    val words = Vector.newBuilder[String]
    val word = new java.lang.StringBuilder
    def finish(): Unit =
      if !word.isEmpty then
        words += word.toString
        word.setLength(0)
    text.codePoints().forEach { original =>
      // The runner takes the base scalar of each character's canonical decomposition.
      val cp = if stripAccents && original >= 128 then Normalizer.normalize(Character.toString(original), Normalizer.Form.NFD).codePointAt(0) else original
      val kind = Character.getType(cp)
      if (cp >= 9 && cp <= 13) || cp == 0x85 || Character.isSpaceChar(cp) then finish()
      else if cp != 0xfffd && !WordPiece.controls(kind) && !(stripAccents && WordPiece.marks(kind)) then
        val point = if lowercase then Character.toLowerCase(cp) else cp
        if WordPiece.separate(cp, kind) then
          finish()
          words += Character.toString(point)
        else word.appendCodePoint(point): Unit
    }
    finish()
    words.result().iterator.flatMap(w => pieces("▁" + w, lookup, longest))

private object WordPiece:
  private val controls = Set[Int](Character.CONTROL, Character.FORMAT, Character.PRIVATE_USE, Character.SURROGATE)
  private val marks = Set[Int](Character.NON_SPACING_MARK, Character.COMBINING_SPACING_MARK, Character.ENCLOSING_MARK)
  private val punctuation = Set[Int](Character.CONNECTOR_PUNCTUATION, Character.DASH_PUNCTUATION,
    Character.START_PUNCTUATION, Character.END_PUNCTUATION, Character.INITIAL_QUOTE_PUNCTUATION,
    Character.FINAL_QUOTE_PUNCTUATION, Character.OTHER_PUNCTUATION)
  private def separate(cp: Int, kind: Int): Boolean =
    punctuation(kind) || (cp >= 33 && cp < 127 && !Character.isLetterOrDigit(cp)) ||
      (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x4e00 && cp <= 0x9fff) ||
      (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x20000 && cp <= 0x2a6df) ||
      (cp >= 0x2a700 && cp <= 0x2b81f) || (cp >= 0x2b820 && cp <= 0x2ceaf) ||
      (cp >= 0x2f800 && cp <= 0x2fa1f)
