package scallama

/** A row of a Markdown table as the page renders it: its cells, where it is, and the name in
  * backticks of its first cell. A row whose line is in a fenced code block, an HTML comment
  * or an indented code block is a sample of the document, not a row of a table.
  */
final case class TableRow(line: Line, cells: Seq[String]):
  def first: String  = cells.headOption.getOrElse("")
  def second: String = cells.lift(1).getOrElse("")
  /** The first cell without its backticks, as the name of a variable or a model. */
  def name: String = first.stripPrefix("`").stripSuffix("`").trim

/** The tables of a document as they render. A document is read outside its fenced code
  * blocks, its HTML comments and its indented code blocks; a `\|` is a bar inside a cell,
  * and the bars at the ends of a row are not cells.
  */
object RulesTables:
  /** The lines of `lines` that the page renders, in order. */
  def rendered(lines: Seq[Line]): Seq[Line] =
    val shown = List.newBuilder[Line]
    var fence: Option[String] = None
    var comment               = false
    for line <- lines do
      val trimmed = line.text.trim
      if comment then comment = !line.text.contains("-->")
      else if fence.isDefined then { if trimmed.startsWith(fence.get) then fence = None }
      else if trimmed.startsWith("```") || trimmed.startsWith("~~~") then fence = Some(trimmed.take(3))
      else if trimmed.startsWith("<!--") then comment = !line.text.contains("-->")
      else if line.text.startsWith("    ") || line.text.startsWith("\t") then ()
      else shown += line
    shown.result()

  /** The cells of a Markdown table row. */
  def cells(text: String): Seq[String] =
    val body  = text.trim.stripPrefix("|").stripSuffix("|")
    val cells = List.newBuilder[String]
    val cell  = StringBuilder()
    var i     = 0
    while i < body.length do
      val c = body.charAt(i)
      if c == '\\' && i + 1 < body.length && body.charAt(i + 1) == '|' then
        cell += '|'
        i += 2
      else if c == '|' then
        cells += cell.result().trim
        cell.clear()
        i += 1
      else
        cell += c
        i += 1
    cells += cell.result().trim
    cells.result()

  /** The rows of the tables the document renders: a table's header and its separator are not
    * data, so a row whose next line is a separator is the header of a table and is left out.
    */
  def rows(lines: Seq[Line]): Seq[TableRow] =
    val shown = rendered(lines)
    shown.zipWithIndex.collect {
      case (line, at) if line.text.trim.startsWith("|") && !separator(line.text) && !shown.lift(at + 1).exists(next => separator(next.text)) =>
        TableRow(line, cells(line.text))
    }

  private def separator(text: String): Boolean =
    val cells = RulesTables.cells(text)
    cells.nonEmpty && cells.forall(_.matches(":?-{3,}:?"))

  /** The rows of the tables under `heading`, up to the next heading the page renders. */
  def section(lines: Seq[Line], heading: String): Seq[TableRow] =
    val shown = rendered(lines)
    val at    = shown.indexWhere(_.text.trim == heading)
    if at < 0 then Nil
    else rows(shown.drop(at + 1).takeWhile(line => !line.text.trim.startsWith("#")))
