package scallama.server

import java.nio.{ByteBuffer, ByteOrder}
import scallama.{Embedding, EmbeddingLimits, EmbeddingRequests, EncoderTiming, Engine, Rejection, ResponseMemory}
import scala.annotation.tailrec
import JsonFields.Result

/** Request and response bodies for the two embedding protocols. */
private[scallama] object EmbeddingEndpoint:
  val BodyBytes = 4 << 20

  enum Encoding(val bytesPerValue: Long):
    case FloatArray extends Encoding(160L)
    case Base64 extends Encoding(40L)

    def render(vector: Array[Float]): ujson.Value = this match
      case FloatArray => ujson.Arr.from(vector.iterator.map(f => ujson.Num(f.toDouble)))
      case Base64 =>
        val buffer = ByteBuffer.allocate(vector.length * 4).order(ByteOrder.LITTLE_ENDIAN)
        buffer.asFloatBuffer().put(vector)
        ujson.Str(java.util.Base64.getEncoder.encodeToString(buffer.array()))

  def reserve(reservation: ServingBudget#Reservation, items: Int, width: Int, encoding: Encoding,
      nameLength: Int, nativeWidth: Int): Either[HttpError, Unit] =
    // This estimate includes boxed JSON numbers, native vectors, the render buffer and the UTF-8 copy.
    val row = 1024L + 4L * nativeWidth + encoding.bytesPerValue * width
    val envelope = ResponseMemory.envelopeBytes(nameLength)
    val bytes = if items > (Long.MaxValue - envelope) / row then Long.MaxValue else envelope + items * row
    reservation.reserve(bytes) { room =>
      val fit = ((room - envelope).max(0L) / row).min(EmbeddingLimits.Items)
      HttpError(413, "response_too_large",
        s"embedding response exceeds the available host budget of $room bytes (at most $fit inputs fit at width $width)")
    }

private[scallama] enum EmbeddingEndpoint(val path: String):
  case OpenAI extends EmbeddingEndpoint("/v1/embeddings")
  case Ollama extends EmbeddingEndpoint("/api/embed")

  private def invalid(message: String) = Left(HttpError.invalid(message))
  private def integer(v: ujson.Value): Option[Int] = v.numOpt.filter(_.isValidInt).map(_.toInt)

  import EmbeddingEndpoint.Encoding

  private final class Inputs(engine: Engine, truncate: Boolean, gone: () => Boolean, width: Int,
                             encoding: Encoding, reservation: ServingBudget#Reservation):
    private def reserve(count: Int) =
      EmbeddingEndpoint.reserve(reservation, count, width, encoding, nameLength = engine.modelName.length + 7,
        nativeWidth = engine.config.projected.getOrElse(engine.config.dim))

    def texts(items: Seq[String]): Result[Seq[Embedding]] = reserve(items.size).flatMap { _ =>
      EmbeddingRequests.text(engine, items, truncate, gone, EmbeddingLimits.Tokens).left.map(HttpError.of)
    }

    def ids(batch: Seq[ujson.Arr]): Result[Seq[Embedding]] = reserve(batch.size).flatMap { _ =>
      EmbeddingRequests.raw(engine, batch, gone, EmbeddingLimits.Tokens)(readRow).left.map(HttpError.of)
    }

    private def readRow(row: ujson.Arr): Either[Rejection, Array[Int]] =
      if row.arr.length > engine.slotContext then Left(Rejection.ContextOverflow(row.arr.length, engine.slotContext))
      else
        val ids = new Array[Int](row.arr.size)
        @tailrec def fill(index: Int): Either[Rejection, Array[Int]] =
          if index == ids.length then Right(ids)
          else integer(row(index)) match
            case None => Left(Rejection.InvalidInput("token IDs must be integers"))
            case Some(id) =>
              ids(index) = id
              fill(index + 1)
        fill(0)

  private def inputs(value: Option[ujson.Value], request: Inputs): Result[Seq[Embedding]] =
    import request.{ids, texts}
    value match
      case Some(ujson.Str("")) if this == Ollama => texts(Nil)
      case Some(ujson.Str("")) => invalid("'input' cannot be empty")
      case Some(ujson.Str(one)) => texts(Seq(one))
      case Some(row: ujson.Arr) if this == OpenAI && row.arr.nonEmpty && row.arr.forall(_.numOpt.isDefined) => ids(Seq(row))
      case Some(ujson.Arr(items)) if this == Ollama && items.size > EmbeddingLimits.Items =>
        invalid(s"an embedding batch accepts at most ${EmbeddingLimits.Items} inputs")
      case Some(ujson.Arr(items)) if items.size > EmbeddingLimits.Items || (this == OpenAI && items.isEmpty) =>
        invalid(s"an input batch must contain between 1 and ${EmbeddingLimits.Items} inputs")
      case Some(ujson.Arr(items)) if items.forall(_.strOpt.isDefined) =>
        if this == OpenAI && items.exists(_.str.isEmpty) then invalid("input texts cannot be empty")
        else texts(items.toVector.map(_.str))
      case Some(ujson.Arr(items)) if this == OpenAI && items.forall(_.arrOpt.isDefined) =>
        ids(items.toVector.collect { case row: ujson.Arr => row })
      case _ if this == OpenAI => invalid("'input' must be text, token IDs, a list of texts or a list of token-ID arrays")
      case _ => invalid("'input' must be a text or a list of texts")

  def answer(primary: Engine, bytes: Array[Byte], encoder: Option[Engine] = None, gone: () => Boolean = () => false): Either[HttpError, ujson.Value] =
    new ServingBudget().during(answer(primary, bytes, encoder, gone, _))

  def answer(primary: Engine, bytes: Array[Byte], encoder: Option[Engine], gone: () => Boolean,
      reservation: ServingBudget#Reservation): Either[HttpError, ujson.Value] =
    val begin = System.nanoTime()
    for
      body <- EncoderTiming("http-parse", 1)(RequestParser.document(bytes).flatMap(_.objOpt.toRight(HttpError.invalid("expected a JSON object"))))
      name <- body.get("model") match
        case Some(value) => value.strOpt.map(Some(_)).toRight(HttpError.invalid("'model' must be a string"))
        case None if this == Ollama => invalid("'model' must name the loaded model")
        case None => Right(None)
      engine <- name match
        case None => Right(encoder.getOrElse(primary))
        case Some(id) =>
          val key = id.stripSuffix(":latest")
          if primary.embeddingModelName == key then Right(primary)
          else encoder.filter(_.embeddingModelName == key).toRight(HttpError(404, "model_not_found", s"model '$id' is not loaded"))
      truncate <- if this == OpenAI then Right(false) else body.get("truncate") match
        case None => Right(true)
        case Some(v) => v.boolOpt.toRight(HttpError.invalid("'truncate' must be a boolean"))
      wanted <- body.get("dimensions") match
        case None => Right(None)
        case Some(v) => integer(v).map(Some(_)).toRight(HttpError.invalid("'dimensions' must be a positive integer"))
      width <- engine.embeddingDimensions.select(wanted).left.map(HttpError.invalid)
      encoding <- if this == Ollama then Right(Encoding.FloatArray) else body.get("encoding_format") match
        case None | Some(ujson.Str("float")) => Right(Encoding.FloatArray)
        case Some(ujson.Str("base64"))       => Right(Encoding.Base64)
        case _ => invalid("'encoding_format' must be 'float' or 'base64'")
      embedded <- inputs(body.get("input"), Inputs(engine, truncate = truncate, gone, width, encoding, reservation))
    yield
      val count = embedded.foldLeft(0L)(_ + _.tokens).toDouble
      val vectors = EncoderTiming("response-vectors", embedded.size)(embedded.map { e =>
        encoding.render(engine.embeddingDimensions(e.vector, width))
      })
      render(engine, name, count, vectors, begin)

  private def render(engine: Engine, name: Option[String], count: Double, vectors: Seq[ujson.Value], begin: Long): ujson.Obj =
    this match
      case Ollama => ujson.Obj("model" -> name.getOrElse(engine.modelName), "embeddings" -> ujson.Arr.from(vectors),
        "prompt_eval_count" -> count, "load_duration" -> 0, "total_duration" -> (System.nanoTime() - begin).toDouble)
      case OpenAI =>
        val data = vectors.zipWithIndex.map((v, i) => ujson.Obj("object" -> "embedding", "index" -> i, "embedding" -> v))
        ujson.Obj("object" -> "list", "model" -> engine.modelName, "data" -> data,
          "usage" -> ujson.Obj("prompt_tokens" -> count, "total_tokens" -> count))
