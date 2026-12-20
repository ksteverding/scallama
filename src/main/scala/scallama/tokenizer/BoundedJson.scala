package scallama.tokenizer

import scallama.withValue
import upickle.core.TraceVisitor
import scala.util.control.{NoStackTrace, NonFatal}

/** Stops the JSON reader at the opening delimiter of an over-depth container. A
  * historical argument sent as a string starts a second document with its own root.
  */
private[scallama] object BoundedJson:
  enum Problem:
    case TooDeep(path: String, limit: Int)
    case Invalid

  private object Depth extends RuntimeException with NoStackTrace

  private final class Reader(room: Int, numbers: ujson.AstTransformer[ujson.Value]) extends ujson.AstTransformer[ujson.Value]:
    private lazy val child = Reader(room - 1, numbers)
    export numbers.{transform, visitFalse, visitFloat64StringParts, visitNull, visitString, visitTrue}

    def visitArray(length: Int, index: Int) =
      if room <= 0 then throw Depth
      new AstArrVisitor[scala.collection.mutable.ArrayBuffer](ujson.Arr(_)):
        override def subVisitor = child

    def visitJsonableObject(length: Int, index: Int) =
      if room <= 0 then throw Depth
      new AstObjVisitor[upickle.core.LinkedHashMap[String, ujson.Value]](ujson.Obj(_)):
        override def subVisitor = child

  def read(input: ujson.Readable, limit: Int, numbers: ujson.AstTransformer[ujson.Value] = HistoryJson): Either[Problem, ujson.Value] =
    try Right(TraceVisitor.withTrace(true, Reader(limit, numbers))(input.transform(_)))
    catch
      case Depth => Left(Problem.TooDeep("$", limit))
      case e: TraceVisitor.TraceException if e.getCause eq Depth => Left(Problem.TooDeep(e.jsonPath, limit))
      case NonFatal(_) => Left(Problem.Invalid)

  // A streamed call can close on the model thread. Bind the reader's captured
  // limit only while a complete native envelope or XML parameter is decoded.
  private val nativeLimit = ScopedValue.newInstance[Int]()
  def depth: Int = if nativeLimit.isBound then nativeLimit.get() else scallama.Preparation.depth
  def atDepth[A](limit: Int)(decode: => A): A = nativeLimit.withValue(limit)(decode)
  def generated(raw: String): Option[ujson.Value] = read(raw, depth).toOption
