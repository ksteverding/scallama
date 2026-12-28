package scallama.tokenizer

import java.util.BitSet

/** Finds any of a set of literal texts. The match starts at the leftmost position where any
  * text begins, and is the longest text that starts there. A regex alternation of the quoted
  * texts, longest first, finds the same match
  * (`Pattern.compile(texts.sortBy(-_.length).map(Pattern.quote).mkString("|"))`), but such an
  * alternation tries every text at every position of the input. A vocabulary has over a
  * thousand special tokens (most of them reserved), and a prompt of a few thousand words took
  * that search 60 ms on the RTX A4000 host (gpt-oss:20b, 9 December 2026). This search tries
  * only the texts that begin with the character being examined.
  *
  * @param texts the texts to find, none of them empty
  */
private[tokenizer] final class Literals(texts: Seq[String]):
  require(texts.forall(_.nonEmpty), "an empty text matches everywhere")

  /** The texts by their first character, the longest first. */
  private val byFirst: Map[Char, Array[String]] =
    texts.distinct.groupBy(_.head).view.mapValues(_.sortBy(-_.length).toArray).toMap

  private val first = new BitSet(Char.MaxValue + 1)
  byFirst.keysIterator.foreach(c => first.set(c.toInt))

  /** The first match at or after `from`. */
  def find(text: String, from: Int): Option[Literals.Found] =
    Iterator.range(from, text.length).filter(i => first.get(text.charAt(i).toInt)).flatMap { i =>
      byFirst(text.charAt(i)).find(text.startsWith(_, i)).map(found => Literals.Found(i, i + found.length))
    }.nextOption()

private[tokenizer] object Literals:
  /** Where a match lies in the text: `start until end`. */
  final case class Found(start: Int, end: Int)
