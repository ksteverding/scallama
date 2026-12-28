package scallama.cuda

import scallama.{Line, RulesFiles, RulesTables, TableRow}
import scallama.backend.KvOut

/** The names and numbers that `docs/tuning.md` gives for an override are the ones the code
  * accepts, and the code accepts no way that the document does not name. The document is
  * read as it renders: a row of one of its tables, by its cells, so a sample in a comment or
  * a code block is not a row. The code's names come from the definitions the engine uses.
  */
class TuningOptionsSuite extends munit.FunSuite:
  private lazy val rows: Seq[TableRow] = RulesTables.rows(RulesFiles.lines("docs/tuning.md"))

  private def row(variable: String): Option[TableRow] = rows.find(_.name == variable)

  /** The words in backticks of the second cell of the row of `variable`; empty if it has no such row. */
  private def named(variable: String): Seq[String] =
    row(variable).toSeq.flatMap(r => "`([^`]+)`".r.findAllMatchIn(r.second).map(_.group(1)))

  private val routes: Seq[(String, String, Array[String])] = Seq(
    ("SCALLAMA_PRODUCTS", "products", Calibration.Route.values.map(_.name)),
    ("SCALLAMA_ATTENTION", "attention", AttentionPlan.Way.values.map(_.name)),
    ("SCALLAMA_PAGED_ATTENTION", "paged_attention", Overrides.pagedAttentionWays),
    ("SCALLAMA_PAGED_PREPARE", "paged_prepare", PagedAttention.Preparation.values.map(_.name)),
    ("SCALLAMA_Q8_ATTENTION", "q8_attention", Overrides.q8AttentionWays),
    ("SCALLAMA_EXPERTS", "experts", Overrides.expertWays.map(_.name)),
    ("SCALLAMA_ENCODER_ATTENTION", "encoder_attention", EncoderAttention.Route.values.map(_.name)),
    ("SCALLAMA_ENCODER_PLAN", "encoder_plan", CudaEncoderOps.PlanWays),
  )

  test("the ways that docs/tuning.md names for the overrides of a route are the ways the code accepts, and no other") {
    assume(rows.nonEmpty, "docs/tuning.md is not where the tests run")
    for (variable, what, ways) <- routes do
      val documented = named(variable)
      assert(documented.nonEmpty, s"docs/tuning.md has no row for $variable that names its ways in backticks")
      assertEquals(documented.toSet, ways.toSet, s"$variable: the document and the code name different ways")
      for way <- documented do assertEquals(Overrides.named(what, Some(way), ways)(identity), Some(way), s"$variable=$way is not accepted")
      val refused = intercept[IllegalArgumentException](Overrides.named(what, Some("no-such-way"), ways)(identity))
      assert(ways.forall(refused.getMessage.contains), s"$variable: a refusal lists the ways: ${refused.getMessage}")
  }

  test("the simple expert routings are named by an argument of a test, and a variable does not take them") {
    assertEquals(Overrides.expertRoutings.map(_.name).toList, List("host", "slots", "by-use"))
    assertEquals(ExpertWay.values.filter(_.usesCpu).map(_.name).toSet, Set("cpu", "float", "q8", "q8-32"))
    for way <- Overrides.expertRoutings do
      assertEquals(Overrides.expertWay(Some(way.name)), Some(way))
      assert(!Overrides.expertWays.contains(way), way.name)
    for way <- Overrides.expertWays do assertEquals(Overrides.expertWay(Some(way.name)), Some(way))
    assertEquals(Overrides.expertWay(Some("")), None)
    val refused = intercept[IllegalArgumentException](Overrides.expertWay(Some("no-such-way")))
    assertEquals(refused.getMessage, "requirement failed: experts by 'no-such-way' is not known: there is cpu, upload, float, q8, q8-32")
  }

  test("the values that docs/tuning.md names for SCALLAMA_POWER_LIMIT and SCALLAMA_HALF_ROWS are the ones the code takes") {
    assume(rows.nonEmpty, "docs/tuning.md is not where the tests run")
    assertEquals(named("SCALLAMA_POWER_LIMIT").toSet, Set("throttled", "free"))
    assertEquals(named("SCALLAMA_POWER_LIMIT").map(way => Overrides.throttled(None, Some(way))), Seq(Some(true), Some(false)))
    assertEquals(Overrides.throttled(None, None), None)
    assert(intercept[IllegalArgumentException](Overrides.throttled(None, Some("hot"))).getMessage.contains("throttled"))
    assertEquals(row("SCALLAMA_HALF_ROWS").map(_.second), Some("0 or 1"))
    assertEquals(Seq("0", "1", "2", "").map(value => Overrides.halfRows(None, Some(value))), Seq(Some(false), Some(true), None, None))
  }

  test("SCALLAMA_PAGE_ROWS takes a multiple of the scoring piece of at least two pieces, and anything else is the default the document names") {
    assume(rows.nonEmpty, "docs/tuning.md is not where the tests run")
    val piece   = KvOut.Scored
    val default = KvOut.ChoosingDefault
    val values  = row("SCALLAMA_PAGE_ROWS").map(_.second).getOrElse("")
    assertEquals(values, s"a multiple of $piece, at least ${2 * piece} ($default)")
    // The accepted boundary: two pieces, and every multiple above it.
    Seq(2 * piece, 3 * piece, 16, 64, 1024).foreach(n => assertEquals(KvOut.choosingFrom(Some(n.toString)), n, s"$n"))
    // The fallback: below the boundary, not a multiple, not a number, empty, or not set.
    Seq("0", "-8", piece.toString, (2 * piece + 1).toString, "10", "8.0", "eight", "", " 8").foreach(raw => assertEquals(KvOut.choosingFrom(Some(raw)), default, s"'$raw'"))
    assertEquals(KvOut.choosingFrom(None), default)
    assertEquals(default % piece, 0)
    assert(default >= 2 * piece)
  }

  test("a table row in an HTML comment, a fenced code block or an indented code block is not a row of the document") {
    val sample = Seq(
      Line("sample.md", 1, "| Variable | Values |"),
      Line("sample.md", 2, "|---|---|"),
      Line("sample.md", 3, "| `SCALLAMA_REAL` | `one`, `two` |"),
      Line("sample.md", 4, "```"),
      Line("sample.md", 5, "| `SCALLAMA_FENCED` | `three` |"),
      Line("sample.md", 6, "```"),
      Line("sample.md", 7, "<!-- | `SCALLAMA_COMMENT` | `four` | -->"),
      Line("sample.md", 8, "    | `SCALLAMA_INDENTED` | `five` |"),
      Line("sample.md", 9, "| `SCALLAMA_ESCAPED` | `six \\| seven` |"),
    )
    val read = RulesTables.rows(sample)
    assertEquals(read.map(_.name), Seq("SCALLAMA_REAL", "SCALLAMA_ESCAPED"))
    assertEquals(read.map(_.second), Seq("`one`, `two`", "`six | seven`"))
  }
