package scallama

import scala.util.matching.Regex

/** What `RulesSuite` looks for in a line. Every pattern is put together from pieces, so that
  * this file, which is tracked and read like any other, does not contain what it looks for.
  */
object RulesPatterns:
  /** A thing a rule lets through, with the reason: a place (file, a folder ending in `/`, or
    * "" for every file) and what it is.
    */
  final case class Allowed(file: String, pattern: Regex, reason: String):
    def lets(line: Line, found: String): Boolean =
      val place = file.isEmpty || file == line.file || (file.endsWith("/") && line.file.startsWith(file))
      place && pattern.matches(found)

  // A home directory

  private val unixHome    = ("(?:/ho" + "me|/Us" + "ers)/([A-Za-z0-9._-]+)/").r
  private val windowsHome = ("C:" + "\\\\" + "Us" + "ers" + "\\\\").r
  /** Root's home: the path of that name, whole, and what is below it (also after a compiler flag as in `-I/path` and after `:-` in `${VAR:-/path}`); not a longer name or the middle of a longer path. */
  private val rootHome    = ("(?:(?<![A-Za-z0-9_.~$/-])|(?<=[\\s\"'=(]-[A-Za-z])|(?<=:-))/ro" + "ot(?![A-Za-z0-9_-])").r
  /** Names in the place of a real one, as a document writes an example. */
  private val placeholders = Set("you", "user", "USER", "name", "NAME", "me", "username", "yourname", "your-name")

  def homeDirectories(text: String): Seq[String] =
    unixHome.findAllMatchIn(text).filterNot(found => placeholders(found.group(1))).map(_.matched).toSeq ++
      rootHome.findAllIn(text) ++ windowsHome.findAllIn(text)

  // An action of a hosted workflow that is not GitHub's own, or is not named by a commit

  private val used        = """^\s*-?\s*uses:\s*(\S+)""".r
  private val ownByCommit = """actions/[A-Za-z0-9._-]+@[0-9a-f]{40}""".r

  /** What the lines of a workflow use, where that is not one of GitHub's own actions named by a commit. */
  def foreignActions(text: String): Seq[String] =
    text.linesIterator.flatMap(used.findFirstMatchIn).map(_.group(1)).filterNot(name => ownByCommit.matches(name) || name.startsWith("./")).toSeq

  /** The lines of a workflow that start sbt and may be answered by the process that an earlier step left behind. */
  def lingeringSbt(text: String): Seq[String] =
    text.linesIterator.map(_.trim).filter(line => "(?:^|[\\s;&|])sbt\\s+(?!.*--server\\b)(?=-|\")".r.findFirstIn(line).isDefined && !line.startsWith("#")).toSeq

  // An address in a private network (the three private ranges of RFC 1918)

  private val octet = "(?:25[0-5]|2[0-4][0-9]|1?[0-9]{1,2})"
  private val privateAddress =
    s"(?<![0-9.])(?:10(?:\\.$octet){3}|172\\.(?:1[6-9]|2[0-9]|3[01])(?:\\.$octet){2}|192\\.168(?:\\.$octet){2})(?![0-9]|\\.[0-9])".r

  def privateAddresses(text: String): Seq[String] = privateAddress.findAllIn(text).toSeq

  // A mail address

  private val mail = "(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\\.[A-Za-z0-9-]+)*\\.[A-Za-z]{2,}".r

  def mailAddresses(text: String): Seq[String] = mail.findAllIn(text).toSeq

  // An amount of money beside a word of renting

  private val moneySign   = "\\" + "$"
  /** Two digits or a decimal: a dollar sign and one digit is a shell parameter (`$1`), not money. */
  private val amount      = "(?:[0-9][0-9,]*\\.[0-9]+|[0-9]{2,})"
  private val rate        = "(?:/(?:h|hour|hr|GB|GiB)|\\s(?:a|an|per)\\s(?:hour|GB|GiB))"
  private val currency    = "(?i:USD|EUR|GBP)"
  private val dollars     = "(?i:USD|EUR|GBP|dollars?)"
  private val money       = s"(?:(?i:--max-usd)\\s?$amount|(?:US)?$moneySign\\s?$amount$rate?|$currency\\s?$amount$rate?|$amount\\s?$dollars\\b$rate?)".r
  private val rentalWords = "(?i)\\b(?:rent|rented|rental|rentals|renting|vast|instance|instances|offer|offers|listed|booking|booked|host|hosts|hour|hours|GB|GiB|compute|storage|transfer|cost|costs|spend|spent|paid|pay|bill|billed|cap|budget|total|charge|charges|quote|quoted)\\b".r

  /** The amounts of money on a line that also speaks of renting; empty on any other line,
    * so that a number in a measurement or a shell variable is not an amount of money.
    */
  def rentalAmounts(text: String): Seq[String] =
    if rentalWords.findFirstIn(text).isDefined then money.findAllIn(text).toSeq else Nil

  /** The form of a public price of an offer: a rate an hour or a gigabyte, which is a price
    * anyone may read, not an amount this project paid or may spend.
    */
  val publicPrice: Regex =
    s"(?:(?:US)?$moneySign\\s?$amount/(?:h|hour|hr|GB|GiB)|$currency\\s?$amount\\s(?:a|an|per)\\s(?:hour|GB|GiB)|$amount\\s?$dollars\\s(?:a|an|per)\\s(?:hour|GB|GiB))".r

  /** The per-run bound of the rental command in an example, under the owner's cap: the option
    * and its value, so that a bare amount is not let through with it.
    */
  val commandBound: Regex = s"(?i:--max-usd)\\s?$amount".r

  // Stopping processes by a pattern

  private val byPattern  = "pk" + "ill"
  private val everything = "kill" + "all"
  private val search     = "pg" + "rep"
  private val fullLine   = "(?:-[A-Za-z0-9]*f[A-Za-z0-9]*|--full)(?![A-Za-z0-9-])"
  private val patternKill = s"\\b$byPattern\\b[^;|&]*?\\s$fullLine".r
  private val killAll     = s"\\b$everything\\b".r
  private val searchFull  = s"\\b$search\\b[^;|&]*?\\s$fullLine".r
  private val killWord    = "\\bkill\\b".r

  /** Whether a line of code stops processes by what their command line matches. */
  def stopsByPattern(line: String): Boolean =
    patternKill.findFirstIn(line).isDefined || killAll.findFirstIn(line).isDefined ||
      (searchFull.findFirstIn(line).isDefined && killWord.findFirstIn(line).isDefined)

  def isComment(line: String): Boolean =
    val trimmed = line.trim
    trimmed.startsWith("#") || trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*")

  // A test that fails where a model is not installed

  private val modelLookup = """\bval\s+(\w+)\s*=\s*(?:scallama\.model\.)?ModelStore\.(?:resolve|projector|assistant)\b""".r
  private val asksToInstall = """\b(?:assert|fail)\(.*"[^"]*\binstall\s""".r
  private val request = """\bif\b""".r

  /** The indices of the lines of one test source that fail, rather than skip, where a model is
    * not installed: an assertion on a name bound to a lookup in the model store, or an `assert`
    * or `fail` whose message asks to install something. An `if` on the line or on the three
    * before makes it the answer to a request the caller made (a variable that names the model
    * or asks for the card), and lets it be.
    */
  def failsOnAbsentModel(lines: IndexedSeq[String]): Seq[Int] =
    val names = lines.filterNot(isComment).flatMap(line => modelLookup.findFirstMatchIn(line).map(_.group(1))).toSet
    val onName = names.map(name => s"""\\b(?:assert|assertEquals)\\(\\s*!?$name\\.(?:isDefined|isRight|nonEmpty|exists|contains)\\b""".r)
    lines.indices.filter { at =>
      val line = lines(at)
      !isComment(line) && (onName.exists(_.findFirstIn(line).isDefined) || asksToInstall.findFirstIn(line).isDefined) &&
        !lines.slice((at - 3).max(0), at + 1).exists(request.findFirstIn(_).isDefined)
    }

  // Environment variables of the engine

  private val variable = ("SCALLAMA" + "_[A-Z0-9_]*[A-Z0-9]").r

  def variables(text: String): Seq[String] = variable.findAllIn(text).toSeq

  // Imports between packages

  /** Whether a line of Scala names the package `target` of scallama: in an import (also in a
    * brace list) or by its full name in the code.
    */
  def refersTo(line: String, target: String): Boolean =
    val ways = Seq(
      s"^\\s*import\\s+scallama\\.$target\\b",             // import scallama.cuda.Driver
      s"^\\s*import\\s+scallama\\.\\{[^}]*\\b$target\\b", // import scallama.{cuda, Engine}
      s"^\\s*import\\s+$target\\.",                       // import cuda.Driver, from inside scallama
      s"\\bscallama\\.$target\\.",                         // scallama.cuda.Driver in the code
    )
    !isComment(line) && ways.exists(_.r.findFirstIn(line).isDefined)

  // Paths of the tools in the documents

  private val toolPath = "(?<![A-Za-z0-9_./-])((?:tools|bin)/[A-Za-z0-9_./*-]*)".r

  /** The paths under `tools/` and `bin/` that a line names, without the punctuation after them. */
  def toolPaths(line: String): Seq[String] =
    toolPath.findAllMatchIn(line).map(_.group(1).replaceAll("[.,-]+$", "")).filter(_.contains("/")).toSeq

  // What the documents and the agents' briefs name: paths, source files and suites

  /** A thing a document names that has to exist: a path below one of the project's folders,
    * a Scala source by its file name, or a test suite by its class name (bare or qualified).
    */
  enum Reference(val name: String):
    case PathNamed(path: String)  extends Reference(path)
    case SourceNamed(file: String) extends Reference(file)
    case SuiteNamed(suite: String) extends Reference(suite)

  private val projectPath = "(?<![A-Za-z0-9_./-])((?:tools|bin|src|docs|research)/[A-Za-z0-9_./*-]*)".r
  private val sourceName  = "(?<![A-Za-z0-9_./-])([A-Z][A-Za-z0-9]*\\.scala)\\b".r
  private val suiteName   = "(?<![A-Za-z0-9_./])((?:scallama(?:\\.[a-z][a-z0-9]*)*\\.)?[A-Z][A-Za-z0-9]*Suite)\\b".r
  /** The names a brief writes in the place of a real one: `NAME.cu`, `scallama.NameSuite`. */
  private val placeholderSuites = Set("NameSuite", "SomeSuite", "OneSuite", "AnotherSuite", "FakeSuite")
  private val placeholderPart   = "\\b(?:NAME|FILE|SUITE)\\b".r

  def references(line: String): Seq[Reference] =
    val paths   = projectPath.findAllMatchIn(line).map(_.group(1).replaceAll("[.,-]+$", "")).filter(_.contains("/"))
      .map(path => Reference.PathNamed(placeholderPart.replaceAllIn(path, "*")))
    val sources = sourceName.findAllMatchIn(line).map(found => Reference.SourceNamed(found.group(1)))
    val suites  = suiteName.findAllMatchIn(line).map(_.group(1)).filterNot(name => placeholderSuites(name.split('.').last))
      .map(Reference.SuiteNamed(_))
    (paths ++ sources ++ suites).toSeq
