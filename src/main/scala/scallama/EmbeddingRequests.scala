package scallama

import java.util.concurrent.CompletableFuture
import scallama.tokenizer.Tokenizer
import scallama.model.Input

/** Framing belongs to the tokenizer. The limit counts both special tokens. */
private[scallama] object EmbeddingRequests:
  def collect[A](items: Seq[A], maximum: Long)(frame: A => Either[Rejection, Array[Int]]): Either[Rejection, Seq[Array[Int]]] =
    val rows = Vector.newBuilder[Array[Int]]
    val it = items.iterator
    @scala.annotation.tailrec def next(total: Long): Either[Rejection, Seq[Array[Int]]] =
      if !it.hasNext then Right(rows.result())
      else frame(it.next()) match
        case Left(error) => Left(error)
        case Right(row) if row.length > maximum - total =>
          Left(Rejection.InvalidInput(s"embedding request contains at least ${total + row.length} tokens, maximum $maximum"))
        case Right(row) =>
          rows += row
          next(total + row.length)
    if items.size > EmbeddingLimits.Items then Left(Rejection.InvalidInput(s"maximum ${EmbeddingLimits.Items} embedding inputs"))
    else next(0L)

  def tokens(tokenizer: Tokenizer, texts: Seq[String], context: Int, pass: Int, truncate: Boolean, maximum: Long = EmbeddingLimits.Tokens): Either[Rejection, Seq[Array[Int]]] =
    val limit = context.min(pass)
    val start = tokenizer.bos
    val end = tokenizer.closing
    val framing = start.size + end.size
    collect(texts, maximum) { text =>
      EmbeddingCancellation.check()
      val body = tokenizer.embeddingBody(text)
      val length = body.length.toLong + framing
      val room = limit - framing
      if length == 0 then Left(Rejection.EmptyPrompt)
      else if length > limit && (!truncate || room < 0) then
        val needed = length.min(Int.MaxValue).toInt
        Left(if pass < context then Rejection.PassOverflow(needed, pass) else Rejection.ContextOverflow(needed, context))
      else if framing == 0 && length <= limit then Right(body)
      else
        val row = new Array[Int](length.min(limit).toInt)
        start.foreach(row(0) = _)
        System.arraycopy(body, 0, row, start.size, row.length - framing)
        end.foreach(row(row.length - 1) = _)
        Right(row)
    }

  def text(engine: Engine, texts: Seq[String], truncate: Boolean, gone: () => Boolean, maxTokens: Long = EmbeddingLimits.Tokens): Either[Rejection, Seq[Embedding]] =
    EmbeddingCancellation.during(gone) {
      EncoderTiming("tokenize", texts.size)(tokens(engine.tokenizer, texts, engine.slotContext, engine.wholeLimit, truncate, maxTokens))
        .flatMap(submit(engine, _, gone))
    }

  /** Token arrays already describe the complete model input. Never decode or reframe them. */
  def ids(engine: Engine, inputs: Seq[Array[Int]], gone: () => Boolean, maxTokens: Long = EmbeddingLimits.Tokens): Either[Rejection, Seq[Embedding]] =
    raw(engine, inputs, gone, maxTokens)(Right(_))

  def raw[A](engine: Engine, inputs: Seq[A], gone: () => Boolean, maximum: Long)(read: A => Either[Rejection, Array[Int]]): Either[Rejection, Seq[Embedding]] =
    collect(inputs, maximum) { input =>
      if gone() then throw new java.util.concurrent.CancellationException
      read(input).flatMap { a =>
        if a.isEmpty then Left(Rejection.EmptyPrompt)
        else if a.length > engine.slotContext then Left(Rejection.ContextOverflow(a.length, engine.slotContext))
        else if a.length > engine.wholeLimit then Left(Rejection.PassOverflow(a.length, engine.wholeLimit))
        else if a.exists(i => i < 0 || i >= engine.tokenizer.vocabSize) then Left(Rejection.InvalidInput("token ID outside the loaded vocabulary"))
        else Right(a)
      }
    }.flatMap(submit(engine, _, gone))

  private def submit(engine: Engine, inputs: Seq[Array[Int]], gone: () => Boolean): Either[Rejection, Seq[Embedding]] =
    val largest = if inputs.sizeIs == 1 then inputs.head.length else inputs.foldLeft(0)((n, row) => n.max(row.length))
    val outputs = 4L * engine.config.projected.getOrElse(engine.config.dim) * inputs.size
    engine.embeddingWorkspace.check(largest, outputs = outputs).flatMap { _ =>
      send(engine, inputs, gone)
    }

  private def send(engine: Engine, inputs: Seq[Array[Int]], gone: () => Boolean): Either[Rejection, Seq[Embedding]] =
    engine.config.pooling.toRight(Rejection.Unsupported(s"${engine.modelName} is not an embedding model")).flatMap { pooling =>
      if engine.config.architecture.textEncoder then
        val reply = CompletableFuture[Either[Rejection, Seq[Embedding]]]()
        EncoderTiming("queue-and-pass", inputs.size)(engine.submit(Command.Encode(inputs, reply, disconnected = gone), reply))
      else engine.decoderRecovery.embeddings(inputs, gone) {
        inputs.foldLeft[Either[Rejection, Vector[Embedding]]](Right(Vector.empty)) { (before, ids) =>
          before.flatMap { rows =>
            EmbeddingCancellation.during(gone)(EmbeddingCancellation.check())
            val reply = CompletableFuture[Either[Rejection, Embedding]]()
            engine.submit(Command.Embed(Input.tokens(ids), pooling, reply, gone), reply).map(rows :+ _)
          }
        }
      }
    }


  def deliver(command: Command, reply: CompletableFuture[Either[Rejection, Embedding]], count: Int)(read: => Array[Float]): Unit =
    val vector = EmbeddingCancellation.during(() => command.cancelled, () => command.progressed())(read)
    if !command.cancelled then
      command.releaseEmbedding()
      reply.complete(Right(Embedding(vector, count))): Unit
