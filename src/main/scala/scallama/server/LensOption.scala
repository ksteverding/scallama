package scallama.server

import scallama.{ResponseMemory, traverse}
import scallama.model.{LensAsk, LensLayers, LensPositions, LensReading, LensToken, LensWatch}
import scallama.tokenizer.Tokenizer

/** The `"lens"` option of `/v1/chat/completions` and `/v1/completions`, parallel to `logprobs` and
  * `top_logprobs`. The engine reads the lens once the answer is there.
  */
private[server] object LensOption:
  import JsonFields.Result
  import RequestParser.Fields
  import HttpError.invalid

  private inline val MaxTop = 20
  private val Names = Set("layers", "positions", "top", "mask_punctuation", "watch")

  def parse(using fields: Fields): Result[Option[LensAsk]] =
    fields.get("lens") match
      case None => Right(None)
      case Some(obj: ujson.Obj) =>
        val lens = JsonFields(obj, "lens")
        for
          _         <- obj.value.keysIterator.find(!Names(_)).map(name => invalid(s"'lens.$name' is not a recognized lens option")).toLeft(())
          layers    <- readLayers(lens.get("layers"))
          positions <- readPositions(lens.get("positions"))
          top       <- readTop(lens.get("top"))
          mask      <- lens.boolean("mask_punctuation")
          watch     <- readWatch(lens.get("watch"))
        yield Some(LensAsk(layers, positions, top, mask.getOrElse(false), watch = watch))
      case Some(_) => Left(invalid("'lens' must be a JSON object"))

  /** An index of a layer or a position. */
  private object Index:
    def unapply(value: ujson.Value): Option[Int] = value.numOpt.filter(n => n.isValidInt && n >= 0).map(_.toInt)

  private def indices(items: Iterable[ujson.Value], field: String): Result[Seq[Int]] =
    items.toSeq.traverse {
      case Index(i) => Right(i)
      case _        => Left(invalid(s"'$field' must contain non-negative integers"))
    }

  private def readLayers(value: Option[ujson.Value]): Result[Option[LensLayers]] = value match
    case None | Some(ujson.Str("all")) => Right(None)
    case Some(ujson.Str(spec)) =>
      LensLayers.parse(spec).map(Some(_)).toRight(invalid(s"'lens.layers': '$spec' is not 'all', 'every:N' with N at least 1, a layer index, or a range such as '10-20'"))
    case Some(Index(layer))     => Right(Some(LensLayers.Selected(Seq(layer))))
    case Some(ujson.Arr(items)) => indices(items, "lens.layers").map(layers => Some(LensLayers.Selected(layers)))
    case Some(_) => Left(invalid("'lens.layers' must be 'all', 'A-B', 'every:N', a layer index, or an array of layer indices"))

  private def readPositions(value: Option[ujson.Value]): Result[LensPositions] = value match
    case None                         => Right(LensPositions.Last)
    case Some(ujson.Str("generated")) => Right(LensPositions.Generated)
    case Some(ujson.Str(spec))        =>
      LensPositions.parse(spec).toRight(invalid(s"'lens.positions': '$spec' is not 'last', 'last:N' with N at least 1, 'all', 'generated' or a position index"))
    case Some(Index(position))  => Right(LensPositions.Selected(Seq(position)))
    case Some(ujson.Arr(items)) => indices(items, "lens.positions").map(LensPositions.Selected(_))
    case Some(_) => Left(invalid("'lens.positions' must be 'last', 'last:N', 'all', 'generated', a position index, or an array of position indices"))

  private def readTop(value: Option[ujson.Value]): Result[Int] = value match
    case None => Right(LensAsk().top)
    case Some(Index(top)) if top >= 1 && top <= MaxTop => Right(top)
    case Some(_) => Left(invalid(s"'lens.top' must be an integer between 1 and $MaxTop"))

  private def readWatch(value: Option[ujson.Value]): Result[Seq[String]] = value match
    case None => Right(Nil)
    case Some(ujson.Arr(items)) =>
      items.toSeq.traverse {
        case ujson.Str(word) => Right(word)
        case _               => Left(invalid("'lens.watch' must be an array of non-empty strings"))
      }.flatMap(words => LensWatch.validateWords(words).left.map(reason => invalid(s"'lens.watch': $reason")))
    case Some(_) => Left(invalid("'lens.watch' must be an array of non-empty strings"))

  /** What the lens has read, in the shape of `logprobs`. An entry has a position, the token there and
    * the likeliest tokens of each layer. For the prompt these are the ones that would come after the
    * token. For an answer (`generated`) they are the ones that would stand in its place, and `rank` is the
    * place of the token itself among all of them.
    */
  def content(tokenizer: Tokenizer, reading: LensReading, lensName: Option[String] = None, reply: Option[String] = None): ujson.Obj =
    val byRow = reading.cells.groupBy(_.position)
    val rows  = byRow.keys.toSeq.sorted
    // A token of the answer was chosen one position before its own.
    val shown = reading.answer match
      case None         => rows.map(row => (row, row, reading.prompt(row)))
      case Some(answer) => rows.lazyZip(answer).map((row, token) => (row, row + 1, token)).toSeq
    def named(id: Int): Seq[(String, ujson.Value)] =
      val text = tokenizer.decode(Seq(id))
      val raw  = tokenizer.bytes(id)
      ResponseMemory.current.foreach(_.charge(ResponseMemory.tokenBytes(text, raw) - ResponseMemory.TokenEntry))
      Seq("token" -> text, "bytes" -> LogProbsJson.bytes(raw))
    def likely(token: LensToken) = ujson.Obj.from(named(token.id) :+ ("logprob" -> ujson.Num(LogProbsJson.finite(token.logProb))))
    val result = ujson.Obj("generated" -> reading.answer.isDefined, "content" -> ujson.Arr.from(shown.map { (row, position, id) =>
      val layers = byRow(row).sortBy(_.layer).map { cell =>
        val entry = ujson.Obj("layer" -> cell.layer, "top_logprobs" -> cell.top.map(likely))
        if reading.answer.isDefined then cell.outputRank.foreach(rank => entry("rank") = rank)
        entry
      }
      ujson.Obj.from(("position" -> ujson.Num(position)) +: named(id) :+ ("layers" -> ujson.Arr.from(layers)))
    }))
    if reading.masked then result("mask_punctuation") = true
    lensName.foreach(name => result("lens") = name)
    reading.watch.foreach { report =>
      val hits = report.findings.iterator.map(_.hits.length.toLong).sum
      ResponseMemory.current.foreach(_.charge((report.findings.length + hits) * ResponseMemory.TokenEntry))
      val delivered = reply.fold(report)(LensWatch.withReply(report, _))
      result("watch") = LensWatch.json(tokenizer.bytes, delivered)
    }
    result
