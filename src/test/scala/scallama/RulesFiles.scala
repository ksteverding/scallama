package scallama

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{FileSystems, Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}

/** A line of a tracked file, with where it is, so that a failure can name it. */
final case class Line(file: String, number: Int, text: String):
  def where: String = s"$file:$number"

/** The files that `RulesSuite` reads: what git tracks, as text. Where git is not there (a
  * source archive), the tree is walked without the folders that are never committed.
  */
object RulesFiles:
  private val notCommitted = Set("target", ".git", "private", ".bsp", ".idea", ".metals", ".bloop")

  private def fromGit(args: String*): Option[Seq[String]] =
    Try {
      val process = ProcessBuilder((Seq("git", "ls-files", "-z") ++ args)*).redirectError(ProcessBuilder.Redirect.DISCARD).start()
      val output  = Using.resource(process.getInputStream)(_.readAllBytes())
      Option.when(process.waitFor() == 0)(String(output, UTF_8).split('\u0000').toSeq.filter(_.nonEmpty))
    }.toOption.flatten

  private def walked: Seq[String] =
    Using.resource(Files.walk(Path.of("."))) { stream =>
      stream.iterator.asScala.toList.filterNot(_.iterator.asScala.exists(part => notCommitted(part.toString))).map(_.normalize.toString)
    }

  /** Whether a tree is an exported one: of the paths an archive leaves out it has none. */
  def exportedBy(leftOut: Seq[String], exists: String => Boolean): Boolean = leftOut.nonEmpty && !leftOut.exists(exists)

  /** Whether this tree is an exported one: an unpacked source archive, or a repository made
    * from one, which has a git index like a development checkout but none of the internal records.
    */
  lazy val archived: Boolean = exportedBy(leftOutBy(lines(".gitattributes").map(_.text)), path => Files.exists(Path.of(path)))

  /** The paths an archive leaves out: `/PATH export-ignore` lines of `.gitattributes`. */
  def leftOutBy(attributes: Seq[String]): Seq[String] =
    attributes.map(_.trim.split("\\s+").toSeq).collect { case Seq(path, "export-ignore") if path.startsWith("/") => path.drop(1) }

  /** Whether `path` is missing here by design: this is an archive, and it leaves the path out. */
  def leftOut(path: String, attributes: Seq[String] = lines(".gitattributes").map(_.text)): Boolean =
    archived && leftOutBy(attributes).exists(out => path == out || path.startsWith(out + "/"))

  /** The tracked files that exist, by name below the root, sorted. */
  lazy val tracked: Seq[String] = fromGit().getOrElse(walked).filter(name => Files.isRegularFile(Path.of(name))).sorted

  /** Working files that could be added to the next commit. Source archives have no index. */
  lazy val candidates: Seq[String] =
    fromGit("--cached", "--others", "--exclude-standard").getOrElse(walked)
      .distinct.filter(name => Files.isRegularFile(Path.of(name)) || Files.isSymbolicLink(Path.of(name))).sorted

  /** The text of a file; none for a file with a NUL byte near its start (an image, a model). */
  def text(file: String): Option[String] =
    Try(Files.readAllBytes(Path.of(file))).toOption.filterNot(_.take(8000).contains(0.toByte)).map(String(_, UTF_8))

  def lines(file: String): Seq[Line] =
    text(file).toSeq.flatMap(_.linesIterator.zipWithIndex.map((line, index) => Line(file, index + 1, line)))

  /** Every line of every tracked text file whose name satisfies `wanted`. */
  def linesOf(wanted: String => Boolean): Seq[Line] = tracked.filter(wanted).flatMap(lines)

  private def firstLine(file: String): String = lines(file).headOption.fold("")(_.text)

  /** A shell script by its name or by its first line. */
  def isShell(file: String): Boolean =
    file.endsWith(".sh") || file.endsWith(".bash") ||
      (firstLine(file).startsWith("#!") && "(ba|z|da)?sh\\b".r.findFirstIn(firstLine(file)).isDefined)

  def isScala(file: String): Boolean = file.endsWith(".scala") || file.endsWith(".sc")

  /** Whether some tracked file or some existing path matches `pattern` (`*` stands for a name). */
  def exists(pattern: String): Boolean =
    if pattern.contains("*") then
      val matcher = FileSystems.getDefault.getPathMatcher(s"glob:$pattern")
      tracked.exists(name => matcher.matches(Path.of(name)))
    else Files.exists(Path.of(pattern))
