package scallama

import scallama.model.{LensReading, LensTap, LensWatch, LensWatchReport}
import scallama.tokenizer.Tokenizer
import java.nio.{ByteBuffer, CharBuffer}
import java.nio.charset.CodingErrorAction
import java.nio.charset.StandardCharsets.{ISO_8859_1, UTF_8}
import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.io.Source
import scala.util.{Try, Using}

/** What a lens read, ready to be drawn.
  *
  * @param lens     the kind of lens
  * @param replyFrom the position of the first token of the reply, where the reading has one. From there on a
  *                 layer shows what it would have put in the place of a token, and before it what would
  *                 come after the token.
  * @param tokens   the token at each position
  * @param followed the token whose rank the page shows from layer to layer. Where a position has none,
  *                 the page takes the token of the reply that stands there, or else the likeliest one of
  *                 the highest layer.
  * @param watch    optional watch-word report to mark over the text and grid
  * @param gloss    the English meanings of words, where a list was handed in. It can have one for the whole question
  *                 or the whole reply too.
  * @param asked    what the person wrote, without what the chat template puts around it
  * @param own      the English of the model that was read, where it was asked for ([[LensEnglish]])
  */
private[scallama] final case class LensPicture(model: String, lens: String, replyFrom: Option[Int], tokens: Map[Int, LensPicture.Token],
    followed: Map[Int, LensPicture.Token], cells: Seq[LensPicture.Cell], watch: Option[LensPicture.Watch] = None,
    gloss: Map[String, String] = Map.empty, reply: Option[String] = None, masked: Boolean = false, steering: Option[ujson.Value] = None,
    asked: Option[String] = None, own: Option[Map[String, String]] = None)

/** Draws a reading of a lens as one page for a browser (`scallama lens --html`). The page is the
  * resource `lens/page.html` with the reading in it as JSON. It loads nothing from elsewhere.
  */
private[scallama] object LensPicture:
  /** The likeliest tokens that the page lists for a cell, with their probabilities. */
  val Listed = 10
  /** The likeliest tokens of a cell that the search of the page looks through. `--html` asks for as many. A
    * page of 90 words over 28 layers has 126,000 of them. It is chosen, not measured.
    */
  val Searched = 50
  /** The most layers and positions of a page. A browser takes long to draw a larger grid, and nobody
    * looks through one.
    */
  val MostLayers    = 40
  val MostPositions = 200

  /** A token, known by its bytes. They can be a part of a character. */
  final case class Token(bytes: ArraySeq[Byte], id: Option[Int] = None, special: Boolean = false)

  /** The likeliest tokens after `layer` at `position` with their probabilities, and the rank of the
    * followed token among the allowed tokens, where it is known.
    */
  final case class Cell(layer: Int, position: Int, top: Seq[(Token, Double)], rank: Option[Int])

  /** The second reading at the same cells. A tap's row here is its position in the whole prompt. */
  final case class Comparison(summary: Seq[String], first: Option[LensTap], cells: LensTap => Difference)
  final case class Difference(other: Token, probability: Double, details: String, changed: Boolean, unusual: Boolean)

  /** Watch-word hits as the page draws them over the text and grid. */
  final case class WatchHit(position: Int, layer: Int, rank: Int, probability: Double, token: Token)
  final case class WatchWord(word: String, leading: Boolean, inPrompt: Boolean, inReply: Boolean,
      multiToken: Boolean, tokens: Seq[String], note: Option[String], bestToken: Option[Token], bestRank: Option[Int],
      bestLayer: Option[Int], bestPosition: Option[Int], hits: Seq[WatchHit])
  final case class Watch(threshold: Int, calibrated: Boolean, note: String, words: Seq[WatchWord], sampled: Option[String] = None, reply: Option[String] = None)

  /** What a page with the model behind it asks with: the last question, the most tokens of its reply, and why
    * there is no answer to it. `side` says which of two pages it is, and
    * `reading` which reading it has. With `english` it offers the model's own English.
    */
  final case class Live(prompt: String, tokens: Int, problem: Option[String], side: Int = 0, reading: String = "", english: Boolean = false)

  def of(model: String, lens: String, tokenizer: Tokenizer, reading: LensReading, identify: Boolean = false): LensPicture =
    val words = mutable.Map.empty[Int, Token]
    def token(id: Int) = words.getOrElseUpdate(id, Token(ArraySeq.unsafeWrapArray(tokenizer.bytes(id)), Option.when(identify)(id), tokenizer.isSpecial(id)))
    placed(LensPicture(model, lens, None, Map.empty,
      followed = reading.output.headOption.map(t => reading.prompt.length - 1 -> token(t.id)).toMap,
      cells = reading.cells.map(c => Cell(c.layer, c.position, c.top.map(t => token(t.id) -> t.probability), c.outputRank)),
      masked = reading.masked,
      watch = reading.watch.map(watchOf(_, token))), reading.prompt.map(token), reading.answer.map(_.map(token)))

  /** The places of the text that show the state at `position`, where the text has `end` tokens and the reply begins
    * at `prompt`.
    */
  private[scallama] def places(position: Int, prompt: Int, end: Int): Seq[Int] =
    Seq(position).filter(_ < prompt) ++ Seq(position + 1).filter(at => at >= prompt && at < end)

  /** The picture of a prompt and its reply. In `read` a cell is where its state was read. The state at the last
    * position of the prompt chose the first token of the reply. It stands under both.
    */
  private def placed(read: LensPicture, prompt: Seq[Token], reply: Option[Seq[Token]]): LensPicture =
    val answer = reply.getOrElse(Nil)
    val end    = prompt.length + answer.length
    def places(position: Int) = LensPicture.places(position, prompt.length, end)
    read.copy(
      replyFrom = reply.map(_ => prompt.length),
      tokens = (prompt ++ answer).zipWithIndex.map((token, position) => position -> token).toMap,
      followed = answer.headOption.fold(read.followed)(first => Map(prompt.length - 1 -> first)),
      cells = read.cells.flatMap(cell => places(cell.position).map(at => cell.copy(position = at))),
      watch = read.watch.map(watch => watch.copy(words = watch.words.map(word => word.copy(
        bestPosition = word.bestPosition.flatMap(places(_).lastOption),
        hits = word.hits.flatMap(hit => places(hit.position).lastOption.map(at => hit.copy(position = at))))))),
    )

  private def watchOf(report: LensWatchReport, token: Int => Token): Watch =
    val words = report.findings.map { f =>
      WatchWord(f.spec.word, f.leading, f.inPrompt, f.inReply, f.spec.multiToken, f.spec.encodedTokens, f.spec.note,
        f.best.map(b => token(b.tokenId)), f.best.map(_.rank), f.best.map(_.layer), f.best.map(_.position),
        f.hits.map(h => WatchHit(h.position, h.layer, h.rank, h.probability, token(h.tokenId))))
    }
    Watch(report.threshold, report.calibrated, LensWatch.UncalibratedNote, words, report.sampled, report.reply)

  private def parseWatch(value: ujson.Value): Option[Watch] = Try {
    val obj = value.obj
    val words = obj("words").arr.toSeq.map { item =>
      val w = item.obj
      val best = w.get("best").filterNot(_.isNull).map(_.obj)
      WatchWord(
        word = w("word").str,
        leading = w("leading_prediction").bool,
        bestToken = best.map(b => token(ujson.Obj(b), "token")),
        inPrompt = w("in_prompt").bool,
        inReply = w("in_reply").bool,
        multiToken = w("multi_token").bool,
        tokens = w.get("tokens").fold(Seq.empty[String])(_.arr.map(_.str).toSeq),
        note = w.get("note").flatMap(_.strOpt),
        bestRank = best.map(b => index(b("rank"))),
        bestLayer = best.map(b => index(b("layer"))),
        bestPosition = best.map(b => index(b("position"))),
        hits = w("hits").arr.toSeq.map { h =>
          WatchHit(index(h("position")), index(h("layer")), index(h("rank")), h("probability").num, token(h, "token"))
        },
      )
    }
    Watch(index(obj("threshold")), obj("calibrated").bool, obj.get("note").flatMap(_.strOpt).getOrElse(LensWatch.UncalibratedNote), words,
      obj.get("sampled").flatMap(_.strOpt), obj.get("reply").flatMap(_.strOpt))
  }.toOption

  /** The reading in what `scallama lens --json` printed, or in an answer of the server to a request
    * with a `lens`. Other JSON has none.
    */
  def saved(json: ujson.Value): Option[LensPicture] =
    Try(if json.obj.contains("choices") then answered(json) else printed(json)).toOption.filter(_.cells.exists(_.top.nonEmpty))

  private def printed(json: ujson.Value): LensPicture =
    val output = json("output")
    val masked = json.obj.get("mask_punctuation").exists(_.bool)
    // Old masked files counted punctuation in output_rank. Only the list itself has comparable ranks.
    val oldMask = !masked && json.obj.get("lens").exists(_.str.contains("punctuation hidden"))
    def texts(entries: ujson.Value) = entries.arr.toSeq.map(token(_, "text"))
    placed(LensPicture(json("model").str, json.obj.get("lens").fold("logit lens")(_.str), None, Map.empty,
      followed = output("top").arr.headOption.map(t => index(output("position")) -> token(t, "text")).toMap,
      cells =
        for layer <- json("layers").arr.toSeq; at <- layer("positions").arr
        yield Cell(index(layer("layer")), index(at("position")), at("top").arr.toSeq.map(t => token(t, "text") -> t("probability").num), at.obj.get("output_rank").filterNot(_ => oldMask).map(index)),
      steering = json.obj.get("steering"),
      asked = json.obj.get("asked").map(_.str),
      masked = masked || oldMask,
      watch = json.obj.get("watch").flatMap(parseWatch)), texts(json("prompt")), json.obj.get("reply").map(texts))

  private def answered(json: ujson.Value): LensPicture =
    val lens    = json("choices")(0)("lens")
    val answer  = lens("generated").bool
    val entries = lens("content").arr.toSeq
    val tokens  = entries.map(entry => index(entry("position")) -> token(entry, "token")).toMap
    val kind    = lens.obj.get("lens").flatMap(_.strOpt).getOrElse("logit lens")
    LensPicture(json("model").str, kind, Option.when(answer)(tokens.keysIterator.minOption.getOrElse(0)), tokens, Map.empty,
      for entry <- entries; layer <- entry("layers").arr
      yield Cell(index(layer("layer")), index(entry("position")), layer("top_logprobs").arr.toSeq.map(t => token(t, "token") -> Math.exp(t("logprob").num)), layer.obj.get("rank").map(index)),
      masked = lens.obj.get("mask_punctuation").exists(_.bool),
      watch = lens.obj.get("watch").flatMap(parseWatch),
      reply = json("choices")(0).obj.get("text").orElse(json("choices")(0).obj.get("message").flatMap(_.obj.get("content"))).flatMap(_.strOpt))

  private def index(value: ujson.Value): Int = value.num.toInt

  /** A token in a file: its bytes, or the text in `field` where there are none. */
  private def token(entry: ujson.Value, field: String): Token =
    Token(entry.obj.get("bytes").fold(ArraySeq.unsafeWrapArray(entry(field).str.getBytes(UTF_8)))(_.arr.map(index(_).toByte).to(ArraySeq)),
      special = entry.obj.get("special").exists(_.bool))

  /** The name on the page. A page is made to be passed on, so of a file it has no folders. */
  private def title(model: String): String =
    if model.startsWith("/") || model.endsWith(".gguf") then model.substring(model.lastIndexOf('/') + 1) else model

  /** Keep both ends and the selected layer, exchanging the nearest inner layer if needed. */
  private def sampled(read: IndexedSeq[Int], selected: Int): IndexedSeq[Int] =
    if read.length <= MostLayers then read
    else
      val even = (0 until MostLayers).map(i => read(i * (read.length - 1) / (MostLayers - 1)))
      if even.contains(selected) then even
      else even.updated((1 until MostLayers - 1).minBy(i => (even(i).toLong - selected).abs), selected)

  private def replies(picture: LensPicture, position: Int): Boolean = picture.replyFrom.exists(position >= _)

  /** The page with a reading in it. Of a large one it shows a part and says what is left out. */
  def page(picture: LensPicture, comparison: Option[Comparison] = None, live: Option[Live] = None): String =
    val cells     = picture.cells.filter(_.top.nonEmpty)
    val read      = cells.map(_.layer).distinct.sorted.toIndexedSeq
    val at        = cells.groupBy(_.position)
    val positions = at.keys.toIndexedSeq.sorted
    val (left, shown) = positions.splitAt(positions.length - MostPositions)
    val selected  = comparison.flatMap(_.first).orElse {
      shown.find(replies(picture, _)).orElse(shown.lastOption).map(p => LensTap(at(p).map(_.layer).max, p))
    }
    val layers    = selected.fold(read)(t => sampled(read, t.layer))
    val kept      = selected.filter(t => left.contains(t.row)).fold(shown)(t => shown.updated(0, t.row))
    // The tokens before the text that the page shows. Its heading tells of them.
    val before    = (picture.tokens.size - MostPositions).max(0)
    val leftOut   = Option.when(layers.length < read.length)(s"${read.length - layers.length} of ${read.length} layers") ++
      left.headOption.filterNot(_ => before >= left.length && kept == shown).map(first => if kept == shown then s"positions $first to ${left.last}" else s"${left.length} of ${positions.length} positions")
    val colByPos  = kept.zipWithIndex.toMap
    // Each token is in the page once. The cells name it by its place in this list.
    val tokens    = mutable.LinkedHashMap.empty[Token, Int]
    def named(token: Token): Int = tokens.getOrElseUpdate(token, tokens.size)
    def columnToken(position: Int): Token = picture.tokens.getOrElse(position, at(position).maxBy(_.layer).top.head._1)
    val columns   = kept.map { position =>
      val token = columnToken(position)
      val followed = picture.followed.getOrElse(position, if replies(picture, position) then token else at(position).maxBy(_.layer).top.head._1)
      ujson.Obj("position" -> position, "token" -> named(token), "followed" -> named(followed))
    }
    val rows      = layers.map { layer =>
      kept.map(position => at(position).find(_.layer == layer).fold[ujson.Value](ujson.Null) { cell =>
        val entry = ujson.Obj("top" -> cell.top.take(Listed).map((token, p) => ujson.Arr(named(token), p)),
          "rank" -> cell.rank.fold[ujson.Value](ujson.Null)(ujson.Num(_)))
        if cell.top.length > Listed then entry("more") = cell.top.drop(Listed).map((token, _) => named(token))
        // A close race can disappear in the rounded probabilities of the bars.
        cell.top.lift(1).foreach { case (_, p) => entry("gap") = 100 * (cell.top.head._2 - p) }
        comparison.foreach { pair =>
          val d = pair.cells(LensTap(layer, position))
          entry("difference") = ujson.Obj("other" -> named(d.other), "probability" -> d.probability, "details" -> d.details,
            "changed" -> d.changed, "unusual" -> d.unusual)
        }
        entry
      })
    }
    val textTokens =
      if picture.tokens.nonEmpty then picture.tokens.toSeq.sortBy(_._1).takeRight(MostPositions)
      else kept.map(position => position -> columnToken(position))
    val (replied, asked) = textTokens.partition((position, _) => replies(picture, position))
    val own = picture.asked.flatMap(written(asked, _))
    def words(pieces: Seq[(Int, Token)]) = sentence(pieces).map { case (position, token, letters) =>
      val column = colByPos.get(position).fold("")(c => s""" data-column="$c"""")
      s"""<button type="button" class="text-token${if own.exists(!_.contains(position)) && !replies(picture, position) then " around" else ""}" data-position="$position" data-token="${named(token)}"$column>${html(letters)}</button>"""
    }.mkString
    def turn(name: String, pieces: Seq[(Int, Token)]) =
      val cut = if before > 0 && pieces.headOption == textTokens.headOption then s" <small>The first $before tokens of the text are not shown.</small>" else ""
      s"""<div class="turn"><h2>${name.capitalize}$cut</h2><div class="words" id="$name-words">${words(pieces)}</div></div>"""
    val text = Option.when(asked.nonEmpty)(turn("prompt", asked)).mkString + picture.replyFrom.fold("")(_ => turn("reply", replied))
    for watch <- picture.watch; word <- watch.words; token <- word.bestToken ++ word.hits.map(_.token) do named(token): Unit
    val texts = tokens.keysIterator.map { t =>
      val entry = ujson.Arr(LensCommand.visible(t.bytes.toArray), t.bytes.map(b => f"$b%02x").mkString(" "))
      t.id.foreach(id => entry.arr.addOne(ujson.Num(id)): Unit)
      entry
    }.toSeq
    val meanings = for (token, index) <- tokens.toSeq; (meaning, _) <- english(picture, plain(token)) yield index.toString -> ujson.Str(meaning)
    val reading   = ujson.Obj("model" -> title(picture.model), "lens" -> picture.lens, "leftOut" -> leftOut.mkString(", "),
      "tokens" -> texts, "layers" -> layers, "columns" -> columns, "cells" -> rows,
      "gloss" -> ujson.Obj.from(meanings), "english" -> (Option.when(picture.gloss.nonEmpty)("list") ++ picture.own.map(_ => "model")).toSeq,
      "selected" -> selected.fold(ujson.Arr())(t => ujson.Arr(layers.indexOf(t.layer), kept.indexOf(t.row))))
    comparison.foreach(pair => reading("summary") = pair.summary)
    picture.steering.foreach(control => reading("steering") = control)
    reading("masked") = picture.masked
    reading("sentences") = ujson.Arr.from(Seq("You wrote" -> picture.asked, "The model wrote" -> answer(picture)).collect {
      case (who, Some(text)) => ujson.Arr.from(Seq(who, text.strip) ++ english(picture, text).toSeq.flatMap((meaning, by) => Seq(meaning, by)))
    })
    Some(kept.indexWhere(replies(picture, _))).filter(_ >= 0).foreach(column => reading("replyAt") = column)
    reading("special") = tokens.iterator.collect { case (token, index) if token.special => index }.toSeq
    picture.reply.orElse(picture.watch.flatMap(_.reply)).foreach(text => reading("reply") = text)
    picture.watch.foreach { w =>
      w.sampled.foreach(text => reading("sampled") = text)
      val rowByLayer = layers.zipWithIndex.toMap
      val wordsJson = w.words.map { wd =>
        val shownHits = wd.hits.flatMap { h =>
          colByPos.get(h.position).map { colIdx =>
            ujson.Arr(colIdx, rowByLayer.getOrElse(h.layer, -1), h.layer, h.rank, h.probability, named(h.token))
          }
        }
        val entry = ujson.Obj(
          "word"         -> wd.word,
          "leading"      -> wd.leading,
          "bestToken"    -> wd.bestToken.fold[ujson.Value](ujson.Null)(token => ujson.Num(named(token))),
          "inPrompt"     -> wd.inPrompt,
          "inReply"      -> wd.inReply,
          "multiToken"   -> wd.multiToken,
          "tokens"       -> wd.tokens,
          "totalHits"    -> wd.hits.length,
          "hitTokens"    -> wd.hits.map(_.token).distinct.map(named),
          "bestRank"     -> wd.bestRank.fold[ujson.Value](ujson.Null)(ujson.Num(_)),
          "bestLayer"    -> wd.bestLayer.fold[ujson.Value](ujson.Null)(ujson.Num(_)),
          "bestPosition" -> wd.bestPosition.fold[ujson.Value](ujson.Null)(ujson.Num(_)),
          "hits"         -> shownHits,
        )
        wd.note.foreach(n => entry("note") = n)
        entry
      }
      reading("watch") = ujson.Obj("threshold" -> w.threshold, "calibrated" -> w.calibrated, "note" -> w.note, "words" -> wordsJson)
    }
    live.foreach { live =>
      reading("live") = ujson.Obj("prompt" -> live.prompt, "tokens" -> live.tokens, "side" -> live.side, "reading" -> live.reading, "english" -> live.english, "problem" -> live.problem.fold[ujson.Value](ujson.Null)(ujson.Str(_)))
    }
    val (above, below) = empty.splitAt(empty.indexOf(TextPlace))
    // Only a page that the command serves may ask, and only the command.
    val policy = if live.isDefined then above.replace("default-src 'none';", "default-src 'none'; connect-src 'self'; form-action 'self';") else above
    // Without a "<", no text of the reading can end the element that it stands in.
    policy + text + below.stripPrefix(TextPlace).replace("READING", reading.render().replace("<", "\\u003c"))

  /** Two pages beside each other as one. They go through the layers together. */
  def beside(first: String, second: String): String =
    framed(Seq(first, second).map(page => s"""srcdoc="${html(page).replace("\"", "&quot;")}""""))

  /** The same of pages that are served at two addresses. */
  def besideAt(first: String, second: String): String = framed(Seq(first, second).map(address => s"""src="$address""""))

  private def framed(pages: Seq[String]): String =
    resource("beside").replace("FRAMES", pages.zip(Seq("first", "second")).map((page, name) => s"""<iframe title="The $name question" $page></iframe>""").mkString("\n"))

  /** Where the page has the text, so that it can be read without a script. */
  private inline val TextPlace = "TEXT_VIEW"

  /** The positions whose tokens have a part of `text` in them. Of several places it is the last one that begins and
    * ends with a token, since the question stands behind what the template says first.
    */
  private def written(pieces: Seq[(Int, Token)], text: String): Option[Set[Int]] =
    def raw(bytes: Array[Byte]) = String(bytes, ISO_8859_1)
    val starts = pieces.scanLeft(0)((at, piece) => at + piece._2.bytes.length)
    val whole  = raw(pieces.iterator.flatMap(_._2.bytes).toArray)
    val wanted = raw(text.strip.getBytes(UTF_8))
    val places = Iterator.iterate(whole.indexOf(wanted))(at => whole.indexOf(wanted, at + 1)).takeWhile(_ >= 0).toSeq
    val edges  = starts.toSet
    places.findLast(at => edges(at) && edges(at + wanted.length)).orElse(places.lastOption).filter(_ => wanted.nonEmpty).map { at =>
      pieces.zip(starts).collect { case ((position, token), from) if from < at + wanted.length && from + token.bytes.length > at => position }.toSet
    }

  /** Give a character to the piece that completes it. The decoder leaves incomplete bytes
    * for the next piece. A gap between selected positions starts a new stretch of text.
    */
  private def sentence(pieces: Seq[(Int, Token)]): Seq[(Int, Token, String)] =
    val groups = pieces.zipWithIndex.groupBy { case ((position, _), index) => position - index }
    groups.toSeq.sortBy(_._1).flatMap { case (_, group) =>
      val decoder = UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPLACE)
      val input = ByteBuffer.wrap(group.iterator.flatMap(_._1._2.bytes).toArray)
      val output = CharBuffer.allocate(input.remaining())
      input.limit(0)
      group.map { case ((position, token), _) =>
        input.limit(input.limit() + token.bytes.length)
        decoder.decode(input, output.clear(), input.limit() == input.capacity())
        (position, token, output.flip().toString)
      }
    }

  /** The English of a word or a sentence, and whether it is from the "list" that was handed in or from the "model". */
  private def english(picture: LensPicture, text: String): Option[(String, String)] =
    picture.gloss.get(text.strip).map(_ -> "list").orElse(picture.own.flatMap(_.get(text.strip)).map(_ -> "model"))

  /** The reply as it was delivered, or as its tokens have it. */
  private[scallama] def answer(picture: LensPicture): Option[String] =
    picture.reply.orElse(picture.watch.flatMap(_.reply)).orElse {
      val pieces = picture.tokens.toSeq.sortBy(_._1).filter((position, token) => replies(picture, position) && !token.special)
      Option(sentence(pieces).map((_, _, letters) => letters).mkString).filter(_.nonEmpty)
    }

  private[scallama] def plain(token: Token): String = String(token.bytes.toArray, UTF_8)

  private def html(text: String): String = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

  private def empty: String = resource("page")

  private def resource(name: String): String = Using.resource(Source.fromResource(s"lens/$name.html", getClass.getClassLoader))(_.mkString)
