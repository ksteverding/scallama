package scallama

import scala.collection.immutable.ArraySeq
import scallama.model.{LensCell, LensReading, LensResiduals, LensTap, LensToken}
import scallama.tokenizer.Tokenizer

/** Both reports use the same cells in layer and position order. Token identity comes
  * from the vocabulary, even for two entries with the same bytes.
  */
private[scallama] final class LensReport(left: String, right: String, tokenizer: Tokenizer,
    a: LensReading, b: LensReading, states: Option[LensResiduals.Result]):
  private def tap(cell: LensCell) = LensTap(cell.layer, cell.position)
  private def at(t: LensTap) = s"layer ${t.layer}, position ${t.row}"
  private def text(id: Int) = LensCommand.visible(tokenizer.rawBytes(id))
  private def token(t: LensToken) = s"'${text(t.id)}' (#${t.id})"
  private def pairs = a.cells.iterator.zip(b.cells.iterator)
  private def changed(x: LensCell, y: LensCell) = x.top.head.id != y.top.head.id
  private val flip = pairs.find(changed).map((x, _) => tap(x))
  private val jump = states.flatMap(_.first)

  private def ranges(indices: Seq[Int]): String =
    val sorted = indices.distinct.sorted.toIndexedSeq
    sorted.indices.map(i => sorted(i) - i).runs.map { run =>
      if run.length == 1 then sorted(run.from).toString else s"${sorted(run.from)}-${sorted(run.until - 1)}"
    }.mkString(", ")

  private def rule(result: LensResiduals.Result): String =
    val baseline = result.baseline.fold("one layer, trace limits only")(v => f"8 × first layer median $v%.3g, minimum 0.001")
    f"Look for a relative RMS rise over ${result.threshold}%.3g ($baseline), with RMS error over 1e-5 + 0.001 × scale."

  private def summary: Seq[String] =
    val numeric = states.fold(Seq("Words only. Saved JSON has no residual states. Only shared cells are compared. Only recorded IDs and their bytes or text can be checked.")) { result =>
      val where = jump.fold("No sudden increase in the difference between these runs crossed the limit. Both runs could still be wrong.") { c =>
        f"First unusual residual change at ${at(c.tap)}, stream ${c.stream} (relative RMS ${c.relative}%.4g, rise ${c.step}%.4g)."
      }
      Seq(where, rule(result), "Rounding can change expert choices. A jump is a clue. A difference common to the first layer can be missed.")
    }
    val words = flip.fold("The top tokens agree in every compared cell.")(t => s"First different top token at ${at(t)}.")
    val scope = s"Compared ${a.cells.size} cells in layers ${ranges(a.cells.map(_.layer))} at positions ${ranges(a.cells.map(_.position))}."
    numeric ++ Seq(words, scope,
      s"First reading, $left, chooses ${token(a.output.head)}. Second reading, $right, chooses ${token(b.output.head)}.",
      "Ranks are for each reading’s own final choice at the last position. A dash means unavailable.")

  /** How many of the first tokens are in both cells, and how many of each were compared. */
  private def overlap(x: LensCell, y: LensCell): (Int, Int) =
    val compared = LensPicture.Listed.min(x.top.length).min(y.top.length)
    (x.top.take(compared).map(_.id).intersect(y.top.take(compared).map(_.id)).size, compared)

  private def details(x: LensCell, y: LensCell): String =
    val distance = states.fold("") { result =>
      val c = result.cells(tap(x))
      f"relative RMS ${c.relative}%.4g (stream ${c.stream})  "
    }
    def rank(c: LensCell) = c.outputRank.fold("–")(_.toString)
    val ranks = if x.position == a.prompt.length - 1 then s"  ranks ${rank(x)} / ${rank(y)}" else ""
    val both = overlap(x, y) match
      case (shared, LensPicture.Listed) => s"$shared/${LensPicture.Listed}"
      case (shared, compared)           => s"– ($shared/$compared listed)"
    s"${distance}top ten overlap $both$ranks"

  def lines: Iterator[String] =
    summary.iterator ++ Iterator("layer  position  after  first / second") ++ pairs.map { (x, y) =>
      val mark = if states.exists(_.cells(tap(x)).unusual) then "↑" else " "
      val diff = if changed(x, y) then "≠" else "="
      f"${x.layer}%5d  ${x.position}%8d  '${text(a.prompt(x.position))}'  ${token(x.top.head)} $diff ${token(y.top.head)}  $mark ${details(x, y)}"
    }

  /** The same findings for a script. */
  def json: ujson.Value =
    def place(t: LensTap) = ujson.Obj("layer" -> t.layer, "position" -> t.row)
    def named(t: LensToken) = ujson.Obj("id" -> t.id, "text" -> text(t.id), "probability" -> t.probability)
    def rank(c: LensCell) = c.outputRank.fold[ujson.Value](ujson.Null)(ujson.Num(_))
    val cells = pairs.map { (x, y) =>
      val cell = place(tap(x))
      cell("first") = named(x.top.head)
      cell("second") = named(y.top.head)
      cell("changed") = changed(x, y)
      val (shared, compared) = overlap(x, y)
      cell("shared") = shared
      cell("compared") = compared
      cell("ranks") = ujson.Arr(rank(x), rank(y))
      states.map(_.cells(tap(x))).foreach { c =>
        cell("relative_rms") = c.relative
        cell("rise") = c.step
        cell("stream") = c.stream
        cell("unusual") = c.unusual
      }
      cell
    }
    ujson.Obj("first" -> left, "second" -> right, "threshold" -> states.fold[ujson.Value](ujson.Null)(s => ujson.Num(s.threshold)),
      "first_unusual" -> jump.fold[ujson.Value](ujson.Null)(c => place(c.tap)),
      "first_changed" -> flip.fold[ujson.Value](ujson.Null)(place), "summary" -> summary, "cells" -> cells.toSeq)

  def page: String =
    val picture = LensPicture.of(left, "logit lens comparison", tokenizer, a, identify = true)
    // Only format the details for the cells the browser will show.
    val indexed = pairs.map((x, y) => tap(x) -> (x, y)).toMap
    def difference(t: LensTap): LensPicture.Difference =
      val (x, y) = indexed(t)
      val other = y.top.head
      val ids = s"IDs ${x.top.head.id} / ${other.id}  "
      val word = LensPicture.Token(ArraySeq.unsafeWrapArray(tokenizer.bytes(other.id)), Some(other.id))
      LensPicture.Difference(word, other.probability, ids + details(x, y), changed(x, y), states.exists(_.cells(t).unusual))
    LensPicture.page(picture, Some(LensPicture.Comparison(summary, jump.map(_.tap).orElse(flip), difference)))
