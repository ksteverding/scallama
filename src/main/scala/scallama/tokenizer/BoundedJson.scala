package scallama.tokenizer

import scallama.withValue
import upickle.core.TraceVisitor
import scala.util.control.{NoStackTrace, NonFatal}
import scala.collection.mutable

/** Stops the JSON reader at the opening delimiter of a container that is nested too deeply.
  * A historical argument sent as a string starts a second document with its own root.
  */
private[scallama] object BoundedJson:
  enum Problem:
    case TooDeep(path: String, limit: Int)
    case Invalid

  private object Depth extends RuntimeException with NoStackTrace
  private object LongNumber extends RuntimeException with NoStackTrace

  /** The most characters a number may have. Reading exact digits takes time that grows with
    * the square of their count: 15 s for a million. No field and no tool needs a number near this
    * length.
    */
  val LongestNumber = 1000

  private final class Reader(room: Int, numbers: ujson.AstTransformer[ujson.Value], decimalsAt: Option[Int]) extends ujson.AstTransformer[ujson.Value]:
    private lazy val child = Reader(room - 1, numbers, decimalsAt)
    export numbers.{transform, visitFalse, visitNull, visitString, visitTrue}

    def visitFloat64StringParts(s: CharSequence, decimal: Int, exponent: Int, index: Int): ujson.Value =
      if s.length > LongestNumber then throw LongNumber
      val number = numbers.visitFloat64StringParts(s, decimal, exponent, index)
      // Only a top-level request field can be a seed. Nested arrays need no extra strings.
      if decimalsAt.contains(room) && (decimal >= 0 || exponent >= 0) && number.num.isWhole then
        HistoryJson.DecimalLiteral(number.num, s.toString)
      else number

    def visitArray(length: Int, index: Int) =
      if room <= 0 then throw Depth
      new AstArrVisitor[mutable.ArrayBuffer](ujson.Arr(_)):
        override def subVisitor = child

    def visitJsonableObject(length: Int, index: Int) =
      if room <= 0 then throw Depth
      new AstObjVisitor[upickle.core.LinkedHashMap[String, ujson.Value]](ujson.Obj(_)):
        override def subVisitor = child

  def read(input: ujson.Readable, limit: Int, numbers: ujson.AstTransformer[ujson.Value] = HistoryJson,
      keepFieldDecimals: Boolean = false): Either[Problem, ujson.Value] =
    val reader = Reader(limit, numbers, Option.when(keepFieldDecimals)(limit - 1))
    try Right(TraceVisitor.withTrace(true, reader)(input.transform(_)))
    catch
      case Depth => Left(Problem.TooDeep("$", limit))
      case e: TraceVisitor.TraceException if e.getCause eq Depth => Left(Problem.TooDeep(e.jsonPath, limit))
      case NonFatal(_) => Left(Problem.Invalid)

  // A streamed call can finish on the model thread. The reader's captured limit is bound only
  // while a complete native envelope or XML parameter is decoded.
  private val nativeLimit = ScopedValue.newInstance[Int]()
  def depth: Int = if nativeLimit.isBound then nativeLimit.get() else scallama.Preparation.depth
  def atDepth[A](limit: Int)(decode: => A): A = nativeLimit.withValue(limit)(decode)
  def generated(raw: String): Option[ujson.Value] = read(raw, depth).toOption
