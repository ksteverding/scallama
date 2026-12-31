package scallama.gguf

/** The type code of a GGUF metadata entry and the least space one value takes in a list.
  * A string starts with its eight-byte length. Lists cannot contain lists.
  */
private[gguf] enum MetaType(val code: Int, val minWidth: Int):
  case UInt8   extends MetaType(0, 1)
  case Int8    extends MetaType(1, 1)
  case UInt16  extends MetaType(2, 2)
  case Int16   extends MetaType(3, 2)
  case UInt32  extends MetaType(4, 4)
  case Int32   extends MetaType(5, 4)
  case Float32 extends MetaType(6, 4)
  case Bool    extends MetaType(7, 1)
  case Text    extends MetaType(8, 8)
  case Array   extends MetaType(9, 0)
  case UInt64  extends MetaType(10, 8)
  case Int64   extends MetaType(11, 8)
  case Float64 extends MetaType(12, 8)

private[gguf] object MetaType:
  private val byCode = values.map(t => t.code -> t).toMap

  def fromCode(code: Int): MetaType =
    byCode.getOrElse(code, throw GgufError(s"unknown metadata type $code"))

  def element(code: Int): MetaType = fromCode(code) match
    case MetaType.Array => throw GgufError(s"unknown metadata type $code")
    case tpe            => tpe

/** How a metadata value is read as an `A`. An instance in scope lets `file[A](key)` and
  * `file.get[A](key)` work for that type.
  */
trait MetaReader[A]:
  def read: PartialFunction[MetaValue, A]

object MetaReader:
  private def of[A](pf: PartialFunction[MetaValue, A]): MetaReader[A] = new MetaReader[A] { val read = pf }

  private def outsideInt(text: String): Nothing = throw GgufError(s"$text is outside the range of an Int")

  private[gguf] def checkedInt(value: Long): Int =
    if value.isValidInt then value.toInt else outsideInt(value.toString)

  given int: MetaReader[Int] = of {
    case MetaValue.Num(v)                         => checkedInt(v)
    case MetaValue.WideUnsigned(bits) if bits < 0 => outsideInt(java.lang.Long.toUnsignedString(bits))
    case MetaValue.WideUnsigned(bits)             => checkedInt(bits)
  }
  given long: MetaReader[Long] = of {
    case MetaValue.Num(v)             => v
    case MetaValue.WideUnsigned(bits) => bits
  }
  given float: MetaReader[Float]           = of { case MetaValue.Real(v) => v.toFloat }
  given boolean: MetaReader[Boolean]       = of { case MetaValue.Bool(v) => v }
  given string: MetaReader[String]         = of { case MetaValue.Str(v) => v }
  given strings: MetaReader[IArray[String]] = of { case MetaValue.Strs(v) => v }
  given ints: MetaReader[IArray[Int]]      = of { case MetaValue.Nums(v) => v }
  given longs: MetaReader[IArray[Long]]    = of {
    case MetaValue.Nums(v)  => v.map(_.toLong)
    case MetaValue.Wides(v) => v
  }
  given floats: MetaReader[IArray[Float]]  = of { case MetaValue.Reals(v) => v }
