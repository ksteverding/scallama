package scallama

import scala.collection.concurrent.TrieMap
import scala.util.matching.Regex

/** Where a program reads an environment variable: the sites the project's code uses, found
  * by their shape, so that a name that only stands in a comment, a document, a message or an
  * assignment is not taken for a reader. Built from pieces, like `RulesPatterns`.
  *
  * What is a read, by language:
  *  - Scala: `sys.env.get("X")`, `.getOrElse`, `.contains`, `.apply` or `sys.env("X")`;
  *    `System.getenv("X")`; the project's own `Overrides.named("x", ...)` (reads `SCALLAMA_X`) in the `cuda` package;
  *    and `sys.env.get(Name)` where `Name` is a constant defined as `val Name = "X"`.
  *    In `ServingLimits` and `MediaLimits`, the local readers over an environment map: `number("X", ...)`, `field("X", ...)`.
  *  - Shell: `$X` and `${X...}`; an assignment (`X=1 cmd`, `export X=1`) is not a read.
  *  - Python: `os.environ["X"]`, `os.environ.get("X")`, `os.getenv("X")`, `"X" in os.environ`.
  * A line that is a comment, or the part after a trailing comment, is not read.
  */
object RulesReads:
  private val name   = "(SCALLAMA" + "_[A-Z0-9_]*[A-Z0-9])"
  private val scalaEnv = "(?:sys\\.env(?:\\.(?:get|getOrElse|contains|apply))?|System\\.getenv)\\s*\\("
  private val literal  = s"$scalaEnv\\s*\"$name\"".r
  private val viaConstant = s"$scalaEnv\\s*(?:[A-Za-z_]+\\.)*([A-Za-z_]+)\\s*[),]".r
  private val constant = s"(?:val|def)\\s+([A-Za-z_]+)\\s*(?::\\s*String\\s*)?=\\s*\"$name\"".r
  // `ServingLimits.resolve` and `MediaLimits` read through local readers over an environment map.
  private val limit    = s"\\b(?:number|field|limit)\\s*\\(\\s*\"$name\"".r
  private val limitFiles = Set("src/main/scala/scallama/ServingLimits.scala", "src/main/scala/scallama/MediaLimits.scala")
  private val named    = "\\bnamed\\s*(?:\\[[^\\]]*\\])?\\(\\s*\"([a-z0-9_]+)\"".r
  private val shell    = s"\\$$\\{?$name".r
  private val python   = s"os\\.(?:environ(?:\\.get)?|getenv)\\s*[(\\[]\\s*[\"']$name[\"']".r
  private val pythonIn = s"[\"']$name[\"']\\s+(?:not\\s+)?in\\s+os\\.environ".r

  private val shellKinds = TrieMap.empty[String, Boolean]

  /** Whether a file is a shell script, asked of the disk once for each file. */
  private def shellFile(file: String): Boolean = shellKinds.getOrElseUpdate(file, RulesFiles.isShell(file))

  private def isScalaCode(file: String): Boolean = file.endsWith(".scala") || file.endsWith(".sc") || file.endsWith(".sbt")

  /** A tracked file whose lines can read a variable: not a document, not data. */
  def isCode(file: String): Boolean =
    isScalaCode(file) || file.endsWith(".py") || shellFile(file)

  /** The files among the lines that are code (each file is asked once). */
  private def codeFiles(lines: Seq[Line]): Set[String] = lines.map(_.file).distinct.filter(isCode).toSet

  private val tripleQuoted = "\"\"\"(?s:.*?)\"\"\"".r
  private val singleQuoted = "'[^']*'".r

  /** The lines with the text of triple-quoted Scala strings taken out (their line breaks stay): an example of a read in a
    * string is no read.
    */
  def withoutStrings(lines: Seq[Line]): Seq[Line] =
    val byFile = lines.groupBy(_.file)
    lines.map(_.file).distinct.flatMap { file =>
      val these = byFile(file).sortBy(_.number)
      if !isScalaCode(file) then these
      else
        val masked = tripleQuoted.replaceAllIn(these.map(_.text).mkString("\n"), m => Regex.quoteReplacement("\n" * m.matched.count(_ == '\n')))
        masked.split("\n", -1).toSeq.zip(these).map((text, line) => line.copy(text = text))
    }

  /** A shell line without its single-quoted text, in which nothing is expanded. */
  private def unquoted(text: String): String = singleQuoted.replaceAllIn(text, "''")

  private def code(file: String, line: String): String =
    if RulesPatterns.isComment(line) then ""
    else if isScalaCode(file) then line.replaceFirst("\\s//.*$", "")
    else line.replaceFirst("\\s#.*$", "")

  /** The constants that name a variable, by the name of the constant: `val ParkedVariable = "SCALLAMA_PARKED_MB"`. */
  def constants(lines: Seq[Line]): Map[String, String] =
    lines.filter(line => isScalaCode(line.file)).flatMap(line => constant.findAllMatchIn(code(line.file, line.text)).map(m => m.group(1) -> m.group(2))).toMap

  /** The variables a line reads (`constants` resolves a name that is a constant). */
  def reads(file: String, line: String, constants: Map[String, String]): Seq[String] =
    val text = code(file, line)
    if isScalaCode(file) then
      literal.findAllMatchIn(text).map(_.group(1)).toSeq ++
        viaConstant.findAllMatchIn(text).flatMap(m => constants.get(m.group(1))) ++
        Option.when(limitFiles(file))(limit.findAllMatchIn(text).map(_.group(1))).toSeq.flatten ++
        Option.when(file.startsWith("src/main/scala/scallama/cuda/"))(named.findAllMatchIn(text).map(m => "SCALLAMA" + "_" + m.group(1).toUpperCase)).toSeq.flatten
    else
      // A shell script reads with `$X`, and may carry a Python program in a here-document.
      val inShell = if shellFile(file) then shell.findAllMatchIn(unquoted(text)).map(_.group(1)).toSeq else Nil
      inShell ++ python.findAllMatchIn(text).map(_.group(1)) ++ pythonIn.findAllMatchIn(text).map(_.group(1))

  /** Each variable that is read, with the first line that reads it. */
  def readers(all: Seq[Line]): Map[String, Line] =
    val lines = withoutStrings(all)
    val known = constants(lines)
    val files = codeFiles(lines)
    lines.filter(line => files(line.file)).flatMap(line => reads(line.file, line.text, known).map(_ -> line)).reverse.toMap

  // Variables that are not the project's: the system's and other programs'

  private val anyName       = "([A-Z][A-Z0-9_]*)"
  private val externalScala = s"$scalaEnv\\s*\"$anyName\"".r
  private val externalShell = s"\\$$\\{?$anyName".r
  private val assigned      = "^\\s*(?:export\\s+|local\\s+|readonly\\s+)?([A-Z][A-Z0-9_]*)=".r

  /** The variables of the system and of other programs that a line reads (`sys.env.get("TERM")`,
    * `$JAVA_HOME`): the names that are not the project's own `SCALLAMA_` ones.
    */
  def externalReads(file: String, line: String): Seq[String] =
    val text = code(file, line)
    val found =
      if isScalaCode(file) then externalScala.findAllMatchIn(text).map(_.group(1)).toSeq
      else if shellFile(file) then externalShell.findAllMatchIn(unquoted(text)).map(_.group(1)).toSeq
      else Nil
    found.filterNot(_.startsWith("SCALLAMA" + "_"))

  /** The external variables that the lines of the files in `where` read, each with its first line; a name that the
    * same file assigns is a variable of the script, not an input.
    */
  def externalReaders(all: Seq[Line], where: String => Boolean): Map[String, Line] =
    val lines = withoutStrings(all.filter(line => where(line.file)))
    val own = lines.filter(line => where(line.file) && !isScalaCode(line.file)).flatMap(line => assigned.findFirstMatchIn(code(line.file, line.text)).map(m => line.file -> m.group(1))).toSet
    val files = codeFiles(lines.filter(line => where(line.file)))
    lines.filter(line => files(line.file)).flatMap(line =>
      externalReads(line.file, line.text).filterNot(name => own(line.file -> name)).map(_ -> line)).reverse.toMap

  // A variable that is read as an on switch

  private val onValue    = s"(?<![!A-Za-z])sys\\.env\\.get\\(\"$name\"\\)\\.(?:contains\\(\"[^\"]*\"\\)|exists\\()".r
  private val onPresence = s"(?<![!A-Za-z])sys\\.env\\.contains\\(\"$name\"\\)".r

  /** The variables that a line of Scala reads in the shape of a switch: the feature is on when
    * the variable has a value (`sys.env.get("X").contains("1")`, `.exists(...)`, `sys.env.contains("X")`)
    * and off otherwise. A read that turns something off (`!sys.env.get("X").contains("0")`) or
    * that takes a value to use is not one. A read through a parameter whose default is
    * `sys.env.get("X")` is not seen.
    */
  def switchReads(file: String, line: String): Seq[String] =
    if isScalaCode(file) then
      val text = code(file, line)
      onValue.findAllMatchIn(text).map(_.group(1)).toSeq ++ onPresence.findAllMatchIn(text).map(_.group(1))
    else Nil

  /** Each switch variable that the files of `where` read, with the first line that reads it. */
  def switches(all: Seq[Line], where: String => Boolean): Map[String, Line] =
    withoutStrings(all.filter(line => where(line.file))).flatMap(line => switchReads(line.file, line.text).map(_ -> line)).reverse.toMap
