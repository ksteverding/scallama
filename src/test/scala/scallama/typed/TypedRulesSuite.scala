package scallama.typed

import java.io.File
import java.nio.file.{Files, Path}
import scala.concurrent.duration.Duration
import scala.jdk.CollectionConverters.*

/** Holds the engine to the rules that need types to be checked ([[TypedRules]]). As in `StyleSuite`, a
  * failure is a decision to make: the code changes, or the rule gets an exception with its reason here.
  */
class TypedRulesSuite extends munit.FunSuite:
  override val munitTimeout = Duration(3, "min")
  private val classpath = System.getProperty("java.class.path").split(File.pathSeparator).toSeq
  private def classesOf(c: Class[?]): Path = Path.of(c.getProtectionDomain.getCodeSource.getLocation.toURI)

  /** Files where a rule is broken for a reason. */
  private val excepted: Map[(Rule, String), String] = Map(
    (Rule.BackendFault, "scallama/DenseLoading.scala") -> "only a shortage on the card is relieved by moving layers to the processor",
  )

  test("the engine keeps the rules on typed code") {
    val hits = TypedRules.of(classesOf(classOf[scallama.Engine]), classpath)
    val wrong = hits.filterNot(h => excepted.contains((h.rule, h.file)))
    assert(wrong.isEmpty, wrong.groupBy(_.rule).map((rule, at) => s"${rule.why}\n  ${at.map(_.shown).mkString("\n  ")}").mkString("docs/rules.md, typed code:\n", "\n", ""))
    val idle = excepted.keySet.filterNot((rule, file) => hits.exists(h => h.rule == rule && h.file == file))
    assert(idle.isEmpty, s"exceptions that nothing needs any more: ${idle.mkString(", ")}")
  }

  test("each rule finds its samples and nothing beside them") {
    val files = Seq("typed/TypedSamples.scala", "cuda/TypedCardSamples.scala", "typed/SampleConfig.scala")
    val marked = for
      file <- files
      (line, i) <- Files.readAllLines(Path.of("src/test/scala/scallama", file)).asScala.zipWithIndex
      rule <- Rule.values if line.endsWith(s"// $rule")
    yield Hit(rule, s"scallama/$file", i + 1)
    val found = TypedRules.of(classesOf(getClass), classpath, files.map(f => "scallama/" + f.stripSuffix(".scala")))
    assertEquals(found.sortBy(h => (h.file, h.line)).map(h => s"${h.rule} ${h.shown}"), marked.sortBy(h => (h.file, h.line)).map(h => s"${h.rule} ${h.shown}"))
    assertEquals(marked.map(_.rule).toSet, Rule.values.toSet, "a rule without a sample")
  }
