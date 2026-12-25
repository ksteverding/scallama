package scallama

/** The record of a release (`docs/internal/toplist.md`): every must-pass model of the toplist was tried with it and passed. */
class ToplistSuite extends munit.FunSuite:
  private val folder = "docs/internal/toplist"

  /** The rows of a tab-separated page by the names in its first line. */
  private def rows(lines: Seq[String]): Seq[Map[String, String]] =
    lines.filterNot(line => line.isBlank || line.startsWith("#")).map(_.split("\t", -1).toSeq) match
      case names +: values => values.map(names.zip(_).toMap)
      case _               => Nil

  /** Whether the toplist holds for `version`: it was made while 0.3.0 was finished. */
  private def bound(version: String): Boolean =
    version.split('.').toSeq.flatMap(_.toIntOption) match
      case Seq(0, minor, patch) => minor > 3 || minor == 3 && patch >= 1
      case _                    => true

  /** The must-pass models that the record of a version does not show as passed. */
  private def missing(models: Seq[Map[String, String]], record: Seq[Map[String, String]]): Seq[String] =
    models.filter(_.get("state").contains("must")).flatMap(_.get("model")).filterNot { model =>
      val tried = record.filter(_.get("model").contains(model))
      tried.nonEmpty && tried.forall(_.get("correct").contains("passed"))
    }

  test("a model without a row, or with one that did not pass, is missing from a record") {
    val models = rows(Seq("# list", "state\tmodel", "must\ta:1b", "must\tb:1b", "must\tc:1b", "planned\td:1b"))
    val record = rows(Seq("model\tcard\tcorrect", "a:1b\tone\tpassed", "b:1b\tone\tpassed", "b:1b\ttwo\tFAILED"))
    assertEquals(missing(models, record), Seq("b:1b", "c:1b"))
    assert(!bound("0.2.1") && !bound("0.3.0") && bound("0.3.1") && bound("0.4.0") && bound("1.0.0"))
  }

  test("the version in build.sbt has a record in which every must-pass model of the toplist passed") {
    val models = rows(RulesFiles.lines(s"$folder/models.tsv").map(_.text))
    assume(models.nonEmpty, "the internal records are not in an exported tree")
    val version = RulesFiles.lines("build.sbt").map(_.text).collectFirst { case s"ThisBuild / version$_:= \"$number\"$_" => number }
    assert(version.isDefined, "no version in build.sbt")
    version.filter(bound).foreach { number =>
      val record = rows(RulesFiles.lines(s"$folder/$number.tsv").map(_.text))
      assertEquals(missing(models, record), Nil, s"$folder/$number.tsv: see docs/internal/toplist.md")
    }
  }
