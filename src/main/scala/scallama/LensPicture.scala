package scallama

import scallama.model.LensReading
import scallama.tokenizer.Tokenizer
import java.nio.charset.StandardCharsets.UTF_8
import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.io.Source
import scala.util.{Try, Using}

/** What a lens read, ready to be drawn.
  *
  * @param lens     the kind of lens
  * @param answer   whether the tokens belong to an answer. A layer then shows what it would have put in
  *                 the place of a token, and otherwise what would come after it.
  * @param tokens   the token at each position
  * @param followed the token whose rank the page shows from layer to layer. Where a position has none,
  *                 the page takes the likeliest one of the highest layer.
  */
private[scallama] final case class LensPicture(model: String, lens: String, answer: Boolean, tokens: Map[Int, LensPicture.Token],
    followed: Map[Int, LensPicture.Token], cells: Seq[LensPicture.Cell])

/** Draws a reading of a lens as one page for a browser (`scallama lens --html`). The page is the
  * resource `lens/page.html` with the reading in it as JSON. It loads nothing from elsewhere.
  */
private[scallama] object LensPicture:
  /** The likeliest tokens that the page lists for a cell. `--html` asks for as many. */
  val Listed = 10
  /** The most layers and positions of a page. A browser takes long to draw a larger grid, and nobody
    * looks through one.
    */
  val MostLayers    = 40
  val MostPositions = 200

  /** A token, known by its bytes. They can be a part of a character. */
  final case class Token(bytes: ArraySeq[Byte])

  /** The likeliest tokens after `layer` at `position` with their probabilities, and the rank of the
    * followed token in the whole vocabulary, where it is known.
    */
  final case class Cell(layer: Int, position: Int, top: Seq[(Token, Double)], rank: Option[Int])

  def of(model: String, lens: String, tokenizer: Tokenizer, reading: LensReading): LensPicture =
    def token(id: Int) = Token(ArraySeq.unsafeWrapArray(tokenizer.bytes(id)))
    LensPicture(model, lens, answer = false,
      tokens = reading.prompt.zipWithIndex.map((id, position) => position -> token(id)).toMap,
      followed = reading.output.headOption.map(t => reading.prompt.length - 1 -> token(t.id)).toMap,
      cells = reading.cells.map(c => Cell(c.layer, c.position, c.top.map(t => token(t.id) -> t.probability), c.outputRank)))

  /** The reading in what `scallama lens --json` printed, or in an answer of the server to a request
    * with a `lens`. Other JSON has none.
    */
  def saved(json: ujson.Value): Option[LensPicture] =
    Try(if json.obj.contains("choices") then answered(json) else printed(json)).toOption.filter(_.cells.exists(_.top.nonEmpty))

  private def printed(json: ujson.Value): LensPicture =
    val output = json("output")
    LensPicture(json("model").str, json.obj.get("lens").fold("logit lens")(_.str), answer = false,
      tokens = json("prompt").arr.toSeq.zipWithIndex.map((entry, position) => position -> token(entry, "text")).toMap,
      followed = output("top").arr.headOption.map(t => index(output("position")) -> token(t, "text")).toMap,
      cells =
        for layer <- json("layers").arr.toSeq; at <- layer("positions").arr
        yield Cell(index(layer("layer")), index(at("position")), at("top").arr.toSeq.map(t => token(t, "text") -> t("probability").num), at.obj.get("output_rank").map(index)))

  private def answered(json: ujson.Value): LensPicture =
    val lens    = json("choices")(0)("lens")
    val answer  = lens("generated").bool
    val entries = lens("content").arr.toSeq
    val tokens  = entries.map(entry => index(entry("position")) -> token(entry, "token")).toMap
    LensPicture(json("model").str, "logit lens", answer, tokens, if answer then tokens else Map.empty,
      for entry <- entries; layer <- entry("layers").arr
      yield Cell(index(layer("layer")), index(entry("position")), layer("top_logprobs").arr.toSeq.map(t => token(t, "token") -> Math.exp(t("logprob").num)), None))

  private def index(value: ujson.Value): Int = value.num.toInt

  /** A token in a file: its bytes, or the text in `field` where there are none. */
  private def token(entry: ujson.Value, field: String): Token =
    Token(entry.obj.get("bytes").fold(ArraySeq.unsafeWrapArray(entry(field).str.getBytes(UTF_8)))(_.arr.map(index(_).toByte).to(ArraySeq)))

  /** The name on the page. A page is made to be passed on, so of a file it has no folders. */
  private def title(model: String): String =
    if model.startsWith("/") || model.endsWith(".gguf") then model.substring(model.lastIndexOf('/') + 1) else model

  /** The page with a reading in it. Of a large one it shows a part and says what is left out. */
  def page(picture: LensPicture): String =
    val cells     = picture.cells.filter(_.top.nonEmpty)
    val read      = cells.map(_.layer).distinct.sorted.toIndexedSeq
    val layers    = if read.length <= MostLayers then read else (0 until MostLayers).map(i => read(i * (read.length - 1) / (MostLayers - 1)))
    val at        = cells.groupBy(_.position)
    val positions = at.keys.toIndexedSeq.sorted
    val (left, shown) = positions.splitAt(positions.length - MostPositions)
    val leftOut   = Option.when(layers.length < read.length)(s"${read.length - layers.length} of ${read.length} layers") ++
      left.headOption.map(first => s"positions $first to ${left.last}")
    // Each token is in the page once. The cells name it by its place in this list.
    val tokens    = mutable.LinkedHashMap.empty[Token, Int]
    def named(token: Token): ujson.Value = tokens.getOrElseUpdate(token, tokens.size)
    val columns   = shown.map { position =>
      val highest = at(position).maxBy(_.layer).top.head._1
      ujson.Obj("position" -> position, "token" -> named(picture.tokens.getOrElse(position, highest)),
        "followed" -> named(picture.followed.getOrElse(position, highest)))
    }
    val rows      = layers.map { layer =>
      shown.map(position => at(position).find(_.layer == layer).fold[ujson.Value](ujson.Null) { cell =>
        ujson.Obj("top" -> cell.top.take(Listed).map((token, p) => ujson.Arr(named(token), (p * 1e4).round / 1e4)),
          "rank" -> cell.rank.fold[ujson.Value](ujson.Null)(ujson.Num(_)))
      })
    }
    val texts     = tokens.keysIterator.map(t => ujson.Arr(LensCommand.visible(t.bytes.toArray), t.bytes.map(b => f"$b%02x").mkString(" "))).toSeq
    val reading   = ujson.Obj("model" -> title(picture.model), "lens" -> picture.lens, "answer" -> picture.answer, "leftOut" -> leftOut.mkString(", "),
      "tokens" -> texts, "layers" -> layers, "columns" -> columns, "cells" -> rows)
    // Without a "<", no text of the reading can end the element that it stands in.
    empty.replace("READING", reading.render().replace("<", "\\u003c"))

  private def empty: String = Using.resource(Source.fromResource("lens/page.html", getClass.getClassLoader))(_.mkString)
