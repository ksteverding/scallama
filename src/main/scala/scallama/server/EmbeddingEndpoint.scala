package scallama.server

import java.nio.{ByteBuffer, ByteOrder}
import java.util.Base64
import scallama.{Embedding, EmbeddingLimits, EmbeddingRequests, EncoderTiming, Engine, Rejection}

/** Request and response bodies for the two embedding protocols. */
private[scallama] object EmbeddingEndpoint:
  val BodyBytes = 4 << 20

  def reserve(reservation: ServingBudget#Reservation, items: Int, width: Int, base64: Boolean,
      nameLength: Int, nativeWidth: Int): Either[Refusal, Unit] =
    // This estimate includes boxed JSON numbers, native vectors, the render buffer and the UTF-8 copy.
    val row = 1024L + 4L * nativeWidth + (if base64 then 40L else 160L) * width
    val envelope = scallama.ResponseMemory.envelopeBytes(nameLength)
    val bytes = if items > (Long.MaxValue - envelope) / row then Long.MaxValue else envelope + items * row
    reservation.reserve(bytes) { room =>
      val fit = ((room - envelope).max(0L) / row).min(EmbeddingLimits.Items)
      Refusal(413, "response_too_large",
        s"embedding response exceeds the available host budget of $room bytes (at most $fit inputs fit at width $width)")
    }

private[scallama] enum EmbeddingEndpoint(val path: String):
  case OpenAI extends EmbeddingEndpoint("/v1/embeddings")
  case Ollama extends EmbeddingEndpoint("/api/embed")

  private def invalid(message: String) = Left(Refusal.invalid(message))
  private def integer(v: ujson.Value): Option[Int] = v.numOpt.filter(_.isValidInt).map(_.toInt)

  private def inputs(value: Option[ujson.Value], engine: Engine, truncate: Boolean, gone: () => Boolean, width: Int, base64: Boolean, reservation: ServingBudget#Reservation): Either[Refusal, Seq[Embedding]] =
    def reserve(n: Int) = EmbeddingEndpoint.reserve(reservation, n, width, base64, engine.modelName.length + 7, engine.config.projected.getOrElse(engine.config.dim))
    def texts(items: Seq[String]) = reserve(items.size).flatMap { _ =>
      EmbeddingRequests.text(engine, items, truncate, gone, EmbeddingLimits.Tokens).left.map(Refusal.of)
    }
    def ids(batch: Seq[ujson.Arr]) = reserve(batch.size).flatMap { _ =>
      EmbeddingRequests.raw(engine, batch, gone, EmbeddingLimits.Tokens) { row =>
        if row.arr.length > engine.slotContext then Left(scallama.Rejection.ContextOverflow(row.arr.length, engine.slotContext))
        else
          val ids = new Array[Int](row.arr.size)
          val invalid = row.arr.indices.exists { i =>
            integer(row(i)) match
              case Some(id) => ids(i) = id; false
              case None => true
          }
          Either.cond(!invalid, ids, Rejection.InvalidInput("token IDs must be integers"))
      }.left.map(Refusal.of)
    }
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

  def answer(primary: Engine, bytes: Array[Byte], encoder: Option[Engine] = None, gone: () => Boolean = () => false): Either[Refusal, ujson.Value] =
    new ServingBudget().during(answer(primary, bytes, encoder, gone, _))

  def answer(primary: Engine, bytes: Array[Byte], encoder: Option[Engine], gone: () => Boolean,
      reservation: ServingBudget#Reservation): Either[Refusal, ujson.Value] =
    val begin = System.nanoTime()
    for
      body <- EncoderTiming("http-parse", 1)(RequestParser.document(bytes).flatMap(_.objOpt.toRight(Refusal.invalid("expected a JSON object"))))
      name <- body.get("model") match
        case Some(value) => value.strOpt.map(Some(_)).toRight(Refusal.invalid("'model' must be a string"))
        case None if this == Ollama => invalid("'model' must name the loaded model")
        case None => Right(None)
      engine <- name match
        case None => Right(encoder.getOrElse(primary))
        case Some(id) =>
          val key = id.stripSuffix(":latest")
          if primary.embeddingModelName == key then Right(primary)
          else encoder.filter(_.embeddingModelName == key).toRight(Refusal(404, "model_not_found", s"model '$id' is not loaded"))
      truncate <- if this == OpenAI then Right(false) else body.get("truncate") match
        case None => Right(true)
        case Some(v) => v.boolOpt.toRight(Refusal.invalid("'truncate' must be a boolean"))
      wanted <- body.get("dimensions") match
        case None => Right(None)
        case Some(v) => integer(v).map(Some(_)).toRight(Refusal.invalid("'dimensions' must be a positive integer"))
      width <- engine.embeddingDimensions.select(wanted).left.map(Refusal.invalid)
      format <- if this == Ollama then Right("float") else body.get("encoding_format") match
        case None => Right("float")
        case Some(v) => v.strOpt.filter(f => f == "float" || f == "base64").toRight(Refusal.invalid("'encoding_format' must be 'float' or 'base64'"))
      embedded <- inputs(body.get("input"), engine, truncate, gone, width, format == "base64", reservation)
    yield
      val count = embedded.foldLeft(0L)(_ + _.tokens).toDouble
      val vectors = EncoderTiming("response-vectors", embedded.size)(embedded.map { e =>
        val vector = engine.embeddingDimensions(e.vector, width)
        if format == "float" then ujson.Arr.from(vector.iterator.map(f => ujson.Num(f.toDouble)))
        else
          val bytes = ByteBuffer.allocate(vector.length * 4).order(ByteOrder.LITTLE_ENDIAN)
          bytes.asFloatBuffer().put(vector)
          ujson.Str(Base64.getEncoder.encodeToString(bytes.array()))
      })
      this match
        case Ollama => ujson.Obj("model" -> name.getOrElse(engine.modelName), "embeddings" -> ujson.Arr.from(vectors),
          "prompt_eval_count" -> count, "load_duration" -> 0, "total_duration" -> (System.nanoTime() - begin).toDouble)
        case OpenAI =>
          val data = vectors.zipWithIndex.map((v, i) => ujson.Obj("object" -> "embedding", "index" -> i, "embedding" -> v))
          ujson.Obj("object" -> "list", "model" -> engine.modelName, "data" -> data,
            "usage" -> ujson.Obj("prompt_tokens" -> count, "total_tokens" -> count))
