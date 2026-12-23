package scallama.sampling

import scala.annotation.tailrec
import scala.collection.immutable.TreeMap

/** What a string may still say, in decoded characters. */
private[sampling] trait JsonText:
  /** Whether a character between the two, both included, can come next. */
  def permits(low: Int, high: Int): Boolean
  def next(cp: Int): Option[JsonText]
  /** What follows the string if it ends here, or None if it cannot. */
  def ending: Option[JsonEnding]

private[sampling] object JsonText:
  object Free extends JsonText:
    def permits(low: Int, high: Int): Boolean = true
    val ending: Option[JsonEnding] = Some(JsonEnding.Value)
    private val same = Some(this)
    def next(cp: Int): Option[JsonText] = same

  /** Text of a bounded length, which JSON Schema counts in Unicode code points. */
  final case class Sized(least: Int, most: Int, length: Int = 0) extends JsonText:
    def permits(low: Int, high: Int): Boolean = length < most
    def next(cp: Int): Option[JsonText] = Option.when(length < most)(copy(length = length + 1))
    def ending: Option[JsonEnding] = Option.when(length >= least)(JsonEnding.Value)

/** The same trie matches decoded enum strings and chooses the continuation after a property name.
  * It is compared by identity: two states that meet again share the trie they came from.
  */
private[sampling] final class JsonNames private (val ending: Option[JsonEnding], branches: TreeMap[Int, JsonNames]) extends JsonText:
  def isEmpty: Boolean = ending.isEmpty && branches.isEmpty
  def permits(low: Int, high: Int): Boolean = branches.minAfter(low).exists(_._1 <= high)
  def next(cp: Int): Option[JsonNames] = branches.get(cp)

  def add(text: String, last: JsonEnding): JsonNames =
    @tailrec
    def descend(at: JsonNames, index: Int, parents: List[(JsonNames, Int)]): JsonNames =
      if index == text.length then
        parents.foldLeft(at.ended(last)) { case (child, (parent, cp)) => parent.joined(cp, child) }
      else
        val cp = text.codePointAt(index)
        descend(at.next(cp).getOrElse(JsonNames.empty), index + Character.charCount(cp), (at, cp) :: parents)
    descend(this, 0, Nil)

  private def ended(last: JsonEnding): JsonNames = new JsonNames(Some(last), branches)
  private def joined(cp: Int, child: JsonNames): JsonNames = new JsonNames(ending, branches.updated(cp, child))

private[sampling] object JsonNames:
  val empty: JsonNames = new JsonNames(None, TreeMap.empty)

private enum Spelling:
  case Plain, Escape
  case Utf8(prefix: Int, remaining: Int, minimum: Int)
  case Hex(prefix: Int, remaining: Int, pairBase: Option[Int])
  case LowSlash(base: Int)
  case LowU(base: Int)

/** Retains a partial character across token boundaries. The text it may hold also bounds
  * the possible scalar values of an unfinished UTF-8 sequence or Unicode escape.
  */
private[sampling] final class JsonString private (text: JsonText, spelling: Spelling):
  import Spelling.*

  def closes(b: Int): Boolean = spelling == Plain && b == '"'
  def ending: Option[JsonEnding] = text.ending

  private def pending(s: Spelling): JsonString = new JsonString(text, s)
  private def permits(low: Int, high: Int): Boolean = low <= high && text.permits(low, high)

  private def decoded(cp: Int): Option[JsonString] = text.next(cp).map(JsonString(_))

  def read(b: Int): Option[JsonString] = spelling match
    case Plain => b match
      case '\\' => Option.when(text.permits(0, Character.MAX_CODE_POINT))(pending(Escape))
      case _ if b >= 0x20 && b < 0x80 => decoded(b)
      case _ if b >= 0xc2 && b <= 0xdf => utf8(b & 0x1f, 1, 0x80)
      case _ if b >= 0xe0 && b <= 0xef => utf8(b & 0x0f, 2, 0x800)
      case _ if b >= 0xf0 && b <= 0xf4 => utf8(b & 7, 3, 0x10000)
      case _ => None
    case Escape => b match
      case '"' | '\\' | '/' => decoded(b)
      case 'b' => decoded(8)
      case 'f' => decoded(12)
      case 'n' => decoded(10)
      case 'r' => decoded(13)
      case 't' => decoded(9)
      case 'u' => Some(pending(Hex(0, 4, None)))
      case _   => None
    case Utf8(prefix, left, min) =>
      Option.when(b >= 0x80 && b <= 0xbf)(b & 63).flatMap(bits => utf8((prefix << 6) | bits, left - 1, min))
    case Hex(prefix, left, base) =>
      val digit = Character.digit(b, 16)
      Option.when(b < 128 && digit >= 0)(digit).flatMap(d => hex((prefix << 4) | d, left - 1, base))
    case LowSlash(base) => Option.when(b == '\\')(pending(LowU(base)))
    case LowU(base)     => Option.when(b == 'u')(pending(Hex(0, 4, Some(base))))

  private def utf8(prefix: Int, left: Int, minimum: Int): Option[JsonString] =
    val bits = 6 * left
    val low  = (prefix << bits).max(minimum)
    val high = (((prefix + 1) << bits) - 1).min(0x10ffff)
    if !permits(low, high.min(0xd7ff)) && !permits(low.max(0xe000), high) then None
    else if left == 0 then decoded(prefix)
    else Some(pending(Utf8(prefix, left, minimum)))

  private def hex(prefix: Int, left: Int, pairBase: Option[Int]): Option[JsonString] =
    val low  = prefix << (4 * left)
    val high = ((prefix + 1) << (4 * left)) - 1
    def base(unit: Int): Int = 0x10000 + ((unit - 0xd800) << 10)
    pairBase match
      case Some(start) =>
        if !permits(start + low.max(0xdc00) - 0xdc00, start + high.min(0xdfff) - 0xdc00) then None
        else if left == 0 then decoded(start + prefix - 0xdc00)
        else Some(pending(Hex(prefix, left, pairBase)))
      case None =>
        val bmp  = permits(low, high.min(0xd7ff)) || permits(low.max(0xe000), high)
        val pair = permits(base(low.max(0xd800)), base(high.min(0xdbff)) + 1023)
        if !bmp && !pair then None
        else if left > 0 then Some(pending(Hex(prefix, left, None)))
        else if pair then Some(pending(LowSlash(base(prefix))))
        else decoded(prefix)

private[sampling] object JsonString:
  val free: JsonString = new JsonString(JsonText.Free, Spelling.Plain)
  def apply(text: JsonText): JsonString =
    if text eq JsonText.Free then free else new JsonString(text, Spelling.Plain)
