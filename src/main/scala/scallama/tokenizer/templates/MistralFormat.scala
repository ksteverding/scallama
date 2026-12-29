package scallama.tokenizer.templates

import Mistral.Format
import Format.*
import java.util.regex.Matcher

/** Matches the expressions that write both halves of a call. Tekken vocabularies
  * include controls for several generations, even in files that never use them.
  */
private[templates] object MistralFormat:
  private val DefaultSystem = """\{%-?\s*set\s+default_system_message\s*=\s*'((?:[^'\\]++|\\.)*+)'\s*-?%\}""".r

  /** The system text a template writes where the conversation has none, if it is one literal. */
  def defaultSystem(source: String): Option[String] =
    DefaultSystem.findFirstMatchIn(source).map { found =>
      """\\(.)""".r.replaceAllIn(found.group(1), escaped =>
        Matcher.quoteReplacement(if escaped.group(1) == "n" then "\n" else escaped.group(1)))
    }

  def detect(source: String, system: Boolean, token: String => Boolean): Option[Format] =
    val text = source.filterNot(_.isWhitespace).replace('"', '\'')
    def has(tags: String*) = tags.forall(t => token(t) && text.contains(t))
    val common = has("[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]")
    val block = system && has("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]")
    val named = text.contains("name~'[ARGS]'~arguments") || text.contains("name+'[ARGS]'+arguments") ||
      text.contains("['function']['name']+'[ARGS]'+arguments")
    val list = text.contains("[TOOL_CALLS][") && text.contains("'id':")
    // The templates next to the files of the Ollama store are written in Go's language. They show
    // how a call is written. The rest of the form is the publisher's.
    val stored = text.contains("{{.Function.Name}}")
    val newer = text.contains("[MODEL_SETTINGS]") || text.contains("reasoning_effort")
    if stored then
      if newer || !common || !block then None
      else if text.contains("{{.Function.Name}}[ARGS]{{.Function.Arguments}}") && token("[ARGS]") then Some(Plain)
      else Option.when(text.contains("{{.Function.Name}}[CALL_ID]") && Seq("[CALL_ID]", "[ARGS]", "[TOOL_CONTENT]").forall(token))(Id)
    else if newer || !common then None
    else if text.contains("[CALL_ID]") then
      Option.when(block && !named && !list && has("[CALL_ID]", "[ARGS]", "[TOOL_CONTENT]") &&
        text.contains("[TOOL_CALLS]'+tool['function']['name']+'[CALL_ID]'+tool_call_id+'[ARGS]'+arguments") &&
        text.contains("[TOOL_RESULTS]'+tool_call_id+'[TOOL_CONTENT]"))(Id)
    else if text.contains("[ARGS]") then
      Option.when(block && has("[ARGS]") && named && !list && !text.contains("[TOOL_CONTENT]"))(Plain)
    else if list && block && has("[TOOL_CONTENT]") && text.contains("'name':") && text.contains("'arguments':") &&
        text.contains("[TOOL_RESULTS]'~tool_id~'[TOOL_CONTENT]") then Some(ListContent)
    else if list && !system && text.contains("tool_call.function|tojson") && text.contains("[TOOL_RESULTS]{'content':") &&
        text.contains("'call_id':") && !text.contains("[TOOL_CONTENT]") then Some(ListJson)
    else None
