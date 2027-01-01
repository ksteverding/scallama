package scallama

import java.nio.charset.StandardCharsets.UTF_8
import scala.collection.immutable.ArraySeq
import scallama.LensPicture.{Cell, Comparison, Difference, Token}
import scallama.model.LensTap

class LensComparePictureSuite extends munit.FunSuite:
  private def token(text: String) = Token(ArraySeq.unsafeWrapArray(text.getBytes(UTF_8)))
  private val top = Seq(token("a") -> 0.250000001, token("b") -> 0.249999999)

  private def picture(cells: Seq[Cell]) = LensPicture("m", "logit lens", None, Map.empty, Map.empty, cells)

  private def drawn(page: String): ujson.Value =
    val element = """<script id="reading" type="application/json">"""
    val from    = page.indexOf(element) + element.length
    ujson.read(page.substring(from, page.indexOf("</script>", from)))

  test("a large sparse comparison keeps the first change in view even between sampled layers and near the start of the prompt") {
    val first = LensTap(3, 2)
    val taps  = (0 to 78).map(LensTap(_, 204)) ++ (0 until 204).map(LensTap(0, _)) :+ first
    val cells = taps.map(t => Cell(t.layer, t.row, top, None))
    val same  = Difference(token("a"), 0.25, "same", changed = false, unusual = false)
    val differences = taps.map(_ -> same).toMap.updated(first, same.copy(other = token("b"), changed = true))
      .updated(LensTap(78, 204), same.copy(unusual = true))
    val reading = drawn(LensPicture.page(picture(cells), Some(Comparison(Seq("two readings"), Some(first), differences))))
    val layers  = reading("layers").arr.map(_.num.toInt).toSeq
    val columns = reading("columns").arr.map(_("position").num.toInt).toSeq
    val l       = reading("selected")(0).num.toInt
    val c       = reading("selected")(1).num.toInt
    assertEquals(layers.size, LensPicture.MostLayers)
    assertEquals(layers, layers.distinct.sorted)
    assertEquals((layers.head, layers.last), (0, 78))
    assertEquals(columns, 2 +: Seq.range(6, 205))
    assertEquals(reading("leftOut").str, "39 of 79 layers, 5 of 205 positions")
    assertEquals(LensTap(layers(l), columns(c)), first)
    val rows = reading("cells")
    def marks(row: Int, col: Int) =
      val d = rows(row)(col)("difference")
      (d("changed").bool, d("unusual").bool)
    assertEquals(marks(l, c), (true, false))
    assertEquals(marks(layers.size - 1, columns.size - 1), (false, true))
    assertEquals(marks(0, 0), (false, false))
    assertEquals(rows(l)(1), ujson.Null)
    assertEqualsDouble(rows(l)(c)("gap").num, 2e-7, 1e-14)
  }

  test("the second token, details and summary cannot end the offline page's data element") {
    val hostile = """</ScRiPt><img src=x onerror="bad()"><!--"""
    val tap     = LensTap(5, 9)
    val other   = Difference(token(hostile), 0.321, hostile, changed = true, unusual = true)
    val pair    = Comparison(Seq(hostile), Some(tap), Map(tap -> other))
    val page    = LensPicture.page(picture(Seq(Cell(5, 9, top, None))), Some(pair))
    assert(page.contains("default-src 'none'"))
    assertEquals("(?i)<script|<img|</script|<!--".r.findAllIn(page).toSeq, Seq("<!--", "<script", "</script", "<script", "</script"))
    val reading = drawn(page)
    val diff    = reading("cells")(0)(0)("difference")
    assertEquals(reading("summary")(0).str, hostile)
    assertEquals(diff("details").str, hostile)
    assertEquals(diff("probability").num, other.probability)
    assertEquals(reading("tokens")(diff("other").num.toInt)(0).str, hostile.replace(' ', '·'))
    assert(diff("changed").bool && diff("unusual").bool)
  }

  test("one reading shows a close runner-up gap in percentage points only where a runner-up is known") {
    val single = picture(Seq(Cell(0, 1, top, None), Cell(2, 0, top.take(1), None)))
    val data   = drawn(LensPicture.page(single))
    assertEquals(data("selected"), ujson.Arr(0, 1))
    assertEqualsDouble(data("cells")(0)(1)("gap").num, 2e-7, 1e-14)
    assert(!data("cells")(1)(0).obj.contains("gap"))
    assert(!data("cells")(0)(1).obj.contains("difference"))
    assert(!data.obj.contains("summary"))
  }

  test("equal bytes with different IDs remain separate on the page when the final choices differ") {
    import MadeUpGguf.Meta
    import scallama.model.{LensCell, LensReading, LensToken}
    val meta = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(Seq("<eos>", "a", "a")), "tokenizer.ggml.token_type" -> Meta.Ints(Seq(3, 1, 1)))
    val vocab = MadeUpGguf.withFile(meta, Nil)(tokenizer.Tokenizer.fromGguf)
    val one = LensToken(1, 2f, 0.6)
    val two = LensToken(2, 1f, 0.3)
    val first = LensReading(Seq(1), Seq(LensCell(0, 0, Seq(one, two), Some(1))), Seq(one))
    val second = first.copy(cells = Seq(LensCell(0, 0, Seq(one, two), Some(2))), output = Seq(two))
    val report = LensReport("a", "b", vocab, first, second, None)
    assert(report.lines.exists(_.contains("ranks 1 / 2")))
    val cell = drawn(report.page)("cells")(0)(0)
    assert(cell("difference")("details").str.contains("ranks 1 / 2"))
    assertNotEquals(cell("top")(0)(0), cell("top")(1)(0))
  }
