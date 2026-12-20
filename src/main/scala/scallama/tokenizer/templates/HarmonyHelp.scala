package scallama.tokenizer.templates

import java.util.regex.Matcher

/** Built-in tool manuals are model data. Ollama's template layer keeps the literal
  * Python manual and three conditional browser declarations in its system message.
  * Keep the wording of the installed tag when it supplies these sections.
  */
private object HarmonyHelp:
  private val browserEnd = "} // namespace browser"
  private val operation = """(?s)\s*\{\{-\s*if\s+\$hasBrowser(Search|Open|Find)\s*\}\}(.*?)\s*\{\{-\s*end\s*\}\}""".r

  private def between(text: String, heading: String, end: String): Option[String] =
    val start = text.indexOf(heading)
    Option.when(start >= 0)(text.indexOf(end, start)).filter(_ >= start).map(text.substring(start, _))

  def render(template: String, names: Set[String]): Option[String] =
    val browser = Option.when(names.exists(_.startsWith("browser."))) {
      between(template, "## browser\n", browserEnd).flatMap { section =>
        val body = operation.replaceAllIn(section, m => Matcher.quoteReplacement(
          if names("browser." + m.group(1).toLowerCase(java.util.Locale.ROOT)) then m.group(2) else ""))
        Option.unless(body.contains("{{"))(body + browserEnd)
      }
    }.toSeq
    val python = Option.when(names("python"))(between(template, "## python\n", "{{").map(_.stripTrailing)).toSeq
    val sections = browser ++ python
    Option.when(sections.nonEmpty && sections.forall(_.isDefined))(sections.flatten.mkString("# Tools\n\n", "\n\n", ""))
