package scallama.tokenizer

import java.util.Arrays

/** The field `key` of `value`; none where `value` is not an object or has no such field. */
private[tokenizer] def field(value: ujson.Value, key: String): Option[ujson.Value] = value.objOpt.flatMap(_.get(key))

/** JSON written the way Python's `json.dumps` writes it. It uses `", "` and `": "` as
  * separators and leaves non-ASCII text as it is. Tool definitions have this form in the
  * models' training prompts. A template that asks `json.dumps` for this form gets the
  * separators without the blanks (`dense`) and the keys of every object in their order
  * (`sorted`).
  */
object PyJson:
  import PromptText.*

  /** An integer token writes its digits. Any other number is written as Python's `repr` writes
    * a float. That is the shortest text that reads back as the same double, fixed between
    * 1e-4 and 1e16 and in exponent form outside, always with a decimal point.
    */
  private[tokenizer] def defaultScalar(value: ujson.Value): String = value match
    case n: HistoryJson.IntegerToken => n.digits
    case ujson.Num(number)           => float(number)
    case other                       => other.render()

  private def float(number: Double): String =
    if number.isNaN then "NaN"
    else if number.isInfinite then if number > 0 then "Infinity" else "-Infinity"
    else if number == 0.0 then if java.lang.Double.doubleToRawLongBits(number) < 0 then "-0.0" else "0.0"
    else
      val written = java.lang.Double.toString(number)
      val negative = written.startsWith("-")
      val unsigned = if negative then written.drop(1) else written
      val (mantissa, power) = unsigned.indexOf('E') match
        case -1 => (unsigned, 0)
        case at => (unsigned.take(at), unsigned.drop(at + 1).toInt)
      val (whole, fraction) = mantissa.indexOf('.') match
        case -1 => (mantissa, "")
        case at => (mantissa.take(at), mantissa.drop(at + 1))
      val source = whole + fraction
      val leading = source.takeWhile(_ == '0').length
      val digits = source.dropWhile(_ == '0').reverse.dropWhile(_ == '0').reverse
      val exponent = whole.length + power - leading - 1
      val (shortDigits, shortExponent) = shorten(digits, exponent, negative, number)
      val magnitude =
        if shortExponent >= 16 || shortExponent <= -5 then scientific(shortDigits, shortExponent)
        else plain(shortDigits, shortExponent)
      if negative then "-" + magnitude else magnitude

  /** Java's `Double.toString` always keeps a digit after the point, so a few tiny subnormal
    * numbers have two significant digits where Python's `repr` has one. Try the nearest
    * one-digit decimal when it still reads back as the same double.
    */
  private def shorten(digits: String, exponent: Int, negative: Boolean, number: Double): (String, Int) =
    if digits.length != 2 then (digits, exponent)
    else
      val rounded =
        if digits(1) < '5' then (digits.take(1), exponent)
        else if digits(0) == '9' then ("1", exponent + 1)
        else ((digits(0) + 1).toChar.toString, exponent)
      val (shortDigits, shortExponent) = rounded
      val candidate = (if negative then "-" else "") + scientific(shortDigits, shortExponent)
      if java.lang.Double.parseDouble(candidate) == number then rounded else (digits, exponent)

  private def scientific(digits: String, exponent: Int): String =
    val tail  = if digits.length > 1 then "." + digits.tail else ""
    val shown = math.abs(exponent).toString
    val power = if shown.length < 2 then "0" + shown else shown
    s"${digits.head}${tail}e${if exponent < 0 then '-' else '+'}$power"

  private def plain(digits: String, exponent: Int): String =
    if exponent < 0 then "0." + "0" * (-exponent - 1) + digits
    else if digits.length <= exponent + 1 then digits + "0" * (exponent + 1 - digits.length) + ".0"
    else digits.take(exponent + 1) + "." + digits.drop(exponent + 1)

  def render(value: ujson.Value, indent: Option[Int] = None): String = render(value, indent, defaultScalar)

  private[scallama] def render(value: ujson.Value, indent: Option[Int], scalar: ujson.Value => String): String =
    parts(value, indent, scalar).text

  private[tokenizer] def parts(value: ujson.Value, indent: Option[Int] = None, scalar: ujson.Value => String = defaultScalar, dense: Boolean = false,
      sorted: Boolean = false): PromptText =
    val (between, behindKey) = if dense then (",", ":") else (", ", ": ")
    /** The items of an object or a list: on one line, or one per line when indenting. */
    def items(all: Iterable[PromptText], open: Char, close: Char, depth: Int): PromptText =
      if all.isEmpty then template(s"$open$close")
      else
        indent match
          case None    => template(open.toString) ++ all.joined(between) ++ template(close.toString)
          case Some(n) => template(s"$open\n") ++ all.map(template(" " * (n * (depth + 1))) ++ _).joined(",\n") ++ template(s"\n${" " * (n * depth)}$close")
    def go(v: ujson.Value, depth: Int): PromptText = v match
      case ujson.Obj(fields) =>
        val inOrder = if sorted then fields.toSeq.sortBy(_(0))(using byCodePoints) else fields.toSeq
        items(inOrder.map((k, x) => string(k) ++ template(behindKey) ++ go(x, depth + 1)), '{', '}', depth)
      case ujson.Arr(values) => items(values.map(go(_, depth + 1)), '[', ']', depth)
      case ujson.Str(s)      => string(s)
      case other             => caller(scalar(other))
    go(value, 0)

  /** The order Python gives strings: by their code points. Java compares the two halves of a
    * character beyond U+FFFF separately.
    */
  private[tokenizer] val byCodePoints: Ordering[String] = (a, b) => Arrays.compare(a.codePoints().toArray, b.codePoints().toArray)

  private[tokenizer] def string(s: String): PromptText =
    val escaped = s.flatMap {
      case '"'           => "\\\""
      case '\\'          => "\\\\"
      case '\n'          => "\\n"
      case '\b'          => "\\b"
      case '\f'          => "\\f"
      case '\r'          => "\\r"
      case '\t'          => "\\t"
      case c if c < 0x20 => f"\\u${c.toInt}%04x"
      case c             => c.toString
    }
    template("\"") ++ caller(escaped) ++ template("\"")
