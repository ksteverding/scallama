package scallama

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** Checks the comments of the main sources (`docs/style.md`, "Comments"). */
class CommentStyleSuite extends munit.FunSuite:
  import CommentStyleSuite.*

  private val root = Path.of("src/main/scala/scallama")

  private lazy val sources: Seq[(Path, String)] =
    Using.resource(Files.walk(root))(_.iterator.asScala.filter(_.toString.endsWith(".scala")).toVector).sortBy(_.toString).map(p => p -> Files.readString(p))

  private def headings(page: Path): Set[String] =
    Files.readString(page).linesIterator.filter(_.startsWith("#")).map(_.dropWhile(_ == '#').trim.replace("`", "")).toSet

  test("no comment uses a word that readers did not understand") {
    assume(Files.isDirectory(root), "the sources are not where the tests run")
    val found = for
      (path, text)   <- sources
      (line, number) <- text.linesIterator.zipWithIndex
      word           <- retired(line)
    yield s"$path:${number + 1}: '$word'"
    assert(found.isEmpty, found.mkString("docs/style.md, Comments: use the usual term of the field\n", "\n", ""))
  }

  // A release has no docs/internal, so only pages that are there are looked into.
  test("a heading that a comment cites is on the page") {
    val missing = for
      (path, text)  <- sources
      (page, title) <- citations(text) if Files.isRegularFile(Path.of(page)) && !headings(Path.of(page))(title)
    yield s"$path: $page has no heading \"$title\""
    assert(missing.isEmpty, missing.mkString("\n"))
  }

  test("the checks know a comment from code, a parameter's name and a citation over two lines") {
    assertEquals(retired("val verdict = 1 // the verdict"), Seq("verdict"))
    assertEquals(retired("  * faster at work, see `singleton`"), Seq("at work"))
    assertEquals(retired("  * @param verdict the current set"), Nil)
    assertEquals(retired("""val at = "http://at work""""), Nil)
    assertEquals(citations("  * (`docs/a.md`, \"One\n  * two\"). More"), Seq("docs/a.md" -> "One two"))
  }

object CommentStyleSuite:
  private val words    = """(?i)\b(at work|what stands|gives way|at hand|foresee\w*|verdicts?|singletons?|contests?)\b""".r
  private val comment  = """^\s*(?:/\*\*?|\*|//)(.*)|(?:^|\s)//\s(.*)""".r
  private val citation = """`?(docs/[\w/-]+\.md)`?,\s*(?:\*\s*|//\s*)?"([^"]+)"""".r

  /** The words in the comment of a line that are not to be used. Names of code do not count. */
  def retired(line: String): Seq[String] =
    val text = comment.findFirstMatchIn(line).flatMap(m => Option(m.group(1)).orElse(Option(m.group(2)))).getOrElse("")
    words.findAllIn(text.replaceAll("`[^`]*`|@param \\w+", "")).toSeq

  /** The pages and headings that the comments of `text` cite as `page.md`, "heading". */
  def citations(text: String): Seq[(String, String)] =
    citation.findAllMatchIn(text).map(m => m.group(1) -> m.group(2).replaceAll("\\s*\\n\\s*(\\*|//)\\s*", " ").replace("`", "")).toSeq
