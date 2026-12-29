package scallama.sampling

import java.math.RoundingMode

/** The state of a number or a constant while it is read. Only the byte that follows shows that it has ended. */
private[sampling] trait JsonLiteral:
  def canEnd: Boolean
  def next(b: Int): Option[JsonLiteral]

private[sampling] object JsonLiteral:
  val integer: JsonLiteral = NumberPart.Sign(integer = true)
  val decimal: JsonLiteral = NumberPart.Sign(integer = false)

  /** One of a few numbers or of `true` and `false`, each written in the one spelling given. */
  def among(spellings: Seq[String]): JsonLiteral =
    Spelled(spellings.foldLeft(JsonNames.empty)(_.add(_, JsonEnding.Value)))

  private final case class Spelled(names: JsonNames) extends JsonLiteral:
    def canEnd: Boolean = names.ending.nonEmpty
    def next(b: Int): Option[JsonLiteral] = names.next(b).map(Spelled(_))

/** A number has at most as many digits as JavaScript writes for a double (ECMAScript
  * Number::toString): 21 before the point (JavaScript uses an exponent from 1e21 on), 22 after
  * the point (down to 1e-6 it writes up to 5 zeros, then up to 17 significant digits) and 3 in
  * the exponent (up to 324).
  * llama.cpp bounds the same parts at 16 digits. Without such a bound, a model that would
  * rather write "2.1 million" in an integer field writes digits until its tokens run out.
  */
private[sampling] object NumberDigits:
  val whole    = 21
  val fraction = 22
  val exponent = 3

private enum NumberPart(val canEnd: Boolean) extends JsonLiteral:
  case Sign(integer: Boolean) extends NumberPart(false)
  case FirstDigit(integer: Boolean) extends NumberPart(false)
  case Whole(integer: Boolean, zero: Boolean, digits: Int) extends NumberPart(true)
  case Point extends NumberPart(false)
  case Fraction(digits: Int) extends NumberPart(true)
  case ExponentMark extends NumberPart(false)
  case ExponentSign extends NumberPart(false)
  case ExponentDigits(digits: Int) extends NumberPart(true)

  def next(b: Int): Option[NumberPart] =
    val digit = b >= '0' && b <= '9'
    this match
      case Sign(integer) if b == '-'           => Some(FirstDigit(integer))
      case Sign(integer)                       => Option.when(digit)(Whole(integer, b == '0', 1))
      case FirstDigit(integer)                 => Option.when(digit)(Whole(integer, b == '0', 1))
      case Whole(integer, false, n) if digit   => Option.when(n < NumberDigits.whole)(Whole(integer, false, n + 1))
      case Whole(false, _, _) if b == '.'      => Some(Point)
      case Whole(false, _, _) | Fraction(_) if b == 'e' || b == 'E' => Some(ExponentMark)
      case Point                               => Option.when(digit)(Fraction(1))
      case Fraction(n)                         => Option.when(digit && n < NumberDigits.fraction)(Fraction(n + 1))
      case ExponentMark if b == '-' || b == '+' => Some(ExponentSign)
      case ExponentMark | ExponentSign         => Option.when(digit)(ExponentDigits(1))
      case ExponentDigits(n)                   => Option.when(digit && n < NumberDigits.exponent)(ExponentDigits(n + 1))
      case _ => None

/** A number between two bounds, both included. The bounds are counted in units of the last
  * decimal place that the number may have (none for an integer). The number is written without
  * an exponent, so the digits so far tell which numbers can still follow. A digit is allowed
  * only while one of those numbers fits.
  */
private[sampling] final case class BoundedNumber private (low: BigInt, high: BigInt, places: Int, negative: Boolean,
                                                          digits: BigInt, whole: Int, fraction: Option[Int]) extends JsonLiteral:
  import BoundedNumber.power

  private def within(from: BigInt, to: BigInt): Boolean =
    if negative then from <= -low && to >= -high else from <= high && to >= low

  /** Whether some spelling that begins like this one is within the bounds. */
  private def viable: Boolean = fraction match
    case Some(n) => reaches(digits * power(places - n), power(places - n))
    case None if whole == 0 => within(0, power(NumberDigits.whole + places) - 1)
    case None =>
      val longest = if digits == 0 then 0 else NumberDigits.whole - whole
      (0 to longest).exists(more => reaches(digits * power(more + places), power(more + places)))

  private def reaches(from: BigInt, width: BigInt): Boolean = within(from, from + width - 1)

  def canEnd: Boolean = whole > 0 && !fraction.contains(0) &&
    reaches(digits * power(places - fraction.getOrElse(0)), 1)

  def next(b: Int): Option[BoundedNumber] =
    val longer =
      if b == '-' then Option.when(whole == 0 && !negative)(copy(negative = true))
      else if b == '.' then Option.when(whole > 0 && places > 0 && fraction.isEmpty)(copy(fraction = Some(0)))
      else if b < '0' || b > '9' then None
      else fraction match
        case Some(n) => Option.when(n < places)(copy(digits = digits * 10 + (b - '0'), fraction = Some(n + 1)))
        case None    => Option.when(whole == 0 || digits != 0 && whole < NumberDigits.whole)(copy(digits = digits * 10 + (b - '0'), whole = whole + 1))
    longer.filter(_.viable)

private[sampling] object BoundedNumber:
  private val powers = Vector.iterate(BigInt(1), NumberDigits.whole + NumberDigits.fraction + 1)(_ * 10)
  private def power(n: Int): BigInt = powers(n)

  /** One end of a range. `open` is true when the bound itself is outside. */
  final case class Bound(value: BigDecimal, open: Boolean)

  /** The numbers within all the bounds, or None when no number that can be written lies within them. */
  def apply(integer: Boolean, least: Seq[Bound], most: Seq[Bound]): Option[BoundedNumber] =
    val places  = if integer then 0 else NumberDigits.fraction
    val largest = power(NumberDigits.whole + places) - 1
    def units(bound: Bound, up: Boolean): BigInt =
      val exact   = bound.value.bigDecimal.scaleByPowerOfTen(places)
      val rounded = BigInt(exact.setScale(0, if up then RoundingMode.CEILING else RoundingMode.FLOOR).toBigInteger)
      if bound.open && exact.compareTo(java.math.BigDecimal(rounded.bigInteger)) == 0 then (if up then rounded + 1 else rounded - 1) else rounded
    val low  = least.map(units(_, up = true)).foldLeft(-largest)(_ max _)
    val high = most.map(units(_, up = false)).foldLeft(largest)(_ min _)
    Option.when(low <= high)(new BoundedNumber(low, high, places, false, 0, 0, None))
