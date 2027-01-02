package scallama

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** Which tests the hosted workflow leaves out. A repair whose test needs a downloaded model comes back unseen: such
  * tests are counted by file, and no file gets more of them. A test that is to run there takes a small
  * model of a fixture (`simulation/Family`), a made-up file (`MadeUpGguf`) or, without a card, one of the two
  * models that `tools/test-models.sh` fetches.
  */
class HostedTestsSuite extends CardSuite:
  import HostedTestsSuite.*
  private val sources = Path.of("src/test/scala/scallama")

  test("no file has more tests that need what the hosted workflow has not than it is allowed") {
    assume(Files.isDirectory(sources), "the sources are not where the tests run")
    val found = Using.resource(Files.walk(sources)) { files =>
      files.iterator.asScala.filter(_.toString.endsWith(".scala"))
        .map(file => sources.relativize(file).toString).map(file => file -> bound(Files.readString(sources.resolve(file)), onCard(file)).size).filter(_._2 > 0).toMap
    }
    val allowed = Using.resource(getClass.getResourceAsStream("/tests-not-hosted.tsv"))(in => String(in.readAllBytes)).linesIterator
      .map(_.split("\t")).collect { case Array(file, count) => file -> count.toInt }.toMap
    val more  = (found.toSeq.sorted).filter((file, count) => count > allowed.getOrElse(file, 0))
    val fewer = allowed.toSeq.sorted.filter((file, count) => count > found.getOrElse(file, 0))
    assert(more.isEmpty, more.map((file, count) => s"$file has $count, allowed ${allowed.getOrElse(file, 0)}")
      .mkString("tests that never run in the hosted workflow; give them a small model of a fixture: ", "; ", ""))
    assert(fewer.isEmpty, fewer.map((file, count) => s"$file\t${found.getOrElse(file, 0)}").mkString("fewer than src/test/resources/tests-not-hosted.tsv says; write there:\n", "\n", ""))
  }

  test("the small models that the hosted workflow fetches are where the tests look for them") {
    assume(sys.env.contains("SCALLAMA_TEST_SMALL_MODELS"), "SCALLAMA_TEST_SMALL_MODELS says that they were fetched")
    assert(Fixtures.quantized.isDefined, "no qwen3:0.6b: the tests that need it would skip")
    for file <- Seq(SmolVLMSuite.textWeights("256M"), SmolVLMSuite.projectorWeights("256M")) do assert(Files.isRegularFile(file), file)
  }

  test("the suites that divide their tests among the parts of the workflow are those that the build runs in every part") {
    assume(Files.isDirectory(sources), "the sources are not where the tests run")
    val dividing = Using.resource(Files.list(sources.resolve("simulation"))) { files =>
      files.iterator.asScala.filter(_.toString.endsWith("Suite.scala")).filter(file => "ofThisPart|, DrawnCases:".r.findFirstIn(Files.readString(file)).isDefined)
        .map(_.getFileName.toString.stripSuffix(".scala")).toSet
    }
    assertEquals(named("divided"), dividing, "in one part only, three quarters of its cases would never run")
  }

  test("the longest suites that the build deals out one by one are there") {
    assume(Files.isDirectory(sources), "the sources are not where the tests run")
    val suites = Using.resource(Files.walk(sources))(_.iterator.asScala.map(_.getFileName.toString.stripSuffix(".scala")).toSet)
    assert(named("longest").nonEmpty)
    assertEquals(named("longest") -- suites, Set.empty, "the build goes by the old name of a suite")
  }

  test("the suites of one JVM run one after the other") {
    assume(Files.isRegularFile(Path.of("build.sbt")), "the build is not where the tests run")
    assert(Files.readString(Path.of("build.sbt")).linesIterator.map(_.trim).contains("Test / testForkedParallel := false,"), "sbt 2 runs them at once otherwise, and they share the card")
  }

  /** The names in a list of the build. */
  private def named(list: String): Set[String] =
    val names = s"""val $list = \\w+\\(([^)]*)\\)""".r.findFirstMatchIn(Files.readString(Path.of("build.sbt"))).fold("")(_.group(1))
    "\\w+".r.findAllIn(names).toSet

  test("a condition on a card, on a program of the workflow or on the sources is met there, one on a model is not") {
    def one(condition: String) = bound(s"""assume($condition, "why (not)")""").size
    assertEquals(Seq("Fixtures.hasCuda", "Ffmpeg.available", "Fixtures.hasCuda && Fixtures.parksOnHost", "!SoftCard.present").map(one), Seq(0, 0, 0, 0))
    assertEquals(one("Fixtures.quantized.isDefined"), 0)
    assertEquals(Seq("Fixtures.quantized.isDefined && Fixtures.hasCuda", "ModelStore.resolve(name).isRight", "something.isDefined").map(one), Seq(1, 1, 1))
  }

object HostedTestsSuite:
  /** What a hosted runner, or the software card on it, has. */
  private val Met = """hasCuda|SoftCard|ownDeviceMemory|parksOnHost|hasAsyncCopies|integerTiles|\bblas\b|\bcard\b|cuda\.isDefined|Ffmpeg\.available|the sources|where the tests run|os\.name|SCALLAMA_|isWritable""".r

  /** What the job without a card fetches (`tools/test-models.sh`). The one with the software card has no model. */
  private val Small = """^Fixtures\.quantized\.isDefined(?!.* && )|no local Qwen3 model|needs cached SmolVLM-256M""".r

  /** Whether the tests of a file are for a card, whose job has no model. */
  private def onCard(file: String): Boolean = file.startsWith("cuda/") || file.startsWith("Gpu")

  /** The conditions of `assume` in a source that nothing there meets. */
  private def bound(source: String, onCard: Boolean = false): Seq[String] =
    "\\bassume\\(".r.findAllMatchIn(source).map { found =>
      val depth = source.drop(found.end).iterator.scanLeft(1) { (open, c) => open + (if c == '(' then 1 else if c == ')' then -1 else 0) }
      source.slice(found.end, found.end + depth.takeWhile(_ > 0).size - 1)
    }.filter(condition => (onCard || Small.findFirstIn(condition).isEmpty) && condition.split(" && ").exists(part => Met.findFirstIn(part).isEmpty)).toSeq
