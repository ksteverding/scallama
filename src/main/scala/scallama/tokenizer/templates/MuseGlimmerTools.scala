package scallama.tokenizer.templates

import scallama.tokenizer.*
import scala.annotation.tailrec

/** Calls of the Muse Glimmer format: one `<atem:invoke>` per message with `<atem:parameter>`
  * elements whose text is read as the type the offered function declares.
  */
private[tokenizer] object MuseGlimmerTools extends ToolSyntax:
  import MuseGlimmer.{Message, escHeader, escAttr}

  val markers: Option[Markers[String]] = Some(Markers("<atem:function_calls>", "</atem:function_calls>"))

  def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
    val out = PromptBuilder()
    out ++= " to="
    function.foreach { name =>
      out.call(escHeader(name))
      out ++= (Message + "<atem:function_calls>\n<atem:invoke name=\"")
      out.call(escAttr(name))
      out ++= "\">\n"
    }
    out.text

  private val open = "<atem:function_calls>"
  private val close = "</atem:function_calls>"
  private val invokeOpen = "<atem:invoke name=\""
  private val invokeEnd = "</atem:invoke>"
  private val paramOpen = "<atem:parameter name=\""
  private val paramEnd = "</atem:parameter>"

  private def field(value: ujson.Value, key: String): Option[ujson.Value] = value.objOpt.flatMap(_.get(key))

  private def unescapeAttr(value: String): String =
    value.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")

  private def value(raw: String, declared: Set[String]): Option[ujson.Value] =
    BoundedJson.atDepth(BoundedJson.depth) {
      DeclaredTypes.read(raw, declared) match
        case Right(parsed) => Some(parsed)
        case Left(_: BoundedJson.Problem.TooDeep) => None
        case Left(_) => Some(ujson.Str(raw))
    }

  private def skipWhitespace(text: String, from: Int): Int =
    val at = text.indexWhere(!_.isWhitespace, from)
    if at < 0 then text.length else at

  private def readInvoke(text: String, at: Int, tools: Seq[ujson.Value]): Option[(ToolCall, Int)] =
    val start = skipWhitespace(text, at)
    if !text.startsWith(invokeOpen, start) then None
    else
      val nameStart = start + invokeOpen.length
      val nameEnd = text.indexOf("\"", nameStart)
      if nameEnd < 0 then None
      else
        val afterName = skipWhitespace(text, nameEnd + 1)
        if !text.startsWith(">", afterName) then None
        else
          val name = unescapeAttr(text.substring(nameStart, nameEnd))
          val spec = tools.iterator.map(ChatTemplate.functionObject).flatten.find(fn => field(fn, "name").flatMap(_.strOpt).contains(name))
          val parameters = spec.flatMap(field(_, "parameters"))
          @tailrec def members(at: Int, fields: List[(String, ujson.Value)]): Option[(List[(String, ujson.Value)], Int)] =
            val p = skipWhitespace(text, at)
            if text.startsWith(invokeEnd, p) then Some((fields.reverse, p + invokeEnd.length))
            else if text.startsWith(paramOpen, p) then
              val keyStart = p + paramOpen.length
              val keyEnd = text.indexOf("\"", keyStart)
              if keyEnd < 0 then None
              else
                val tagEnd = skipWhitespace(text, keyEnd + 1)
                if !text.startsWith(">", tagEnd) then None
                else
                  val valueStart = tagEnd + 1
                  val valueEnd = text.indexOf(paramEnd, valueStart)
                  if valueEnd < 0 then None
                  else
                    val key = unescapeAttr(text.substring(keyStart, keyEnd))
                    val declared = parameters.fold(Set.empty[String])(DeclaredTypes.of(_, key))
                    value(text.substring(valueStart, valueEnd), declared) match
                      case None => None
                      case Some(parsed) => members(valueEnd + paramEnd.length, (key -> parsed) :: fields)
            else None
          members(afterName + 1, Nil).map((fields, next) => (ToolCall(name, ujson.Obj.from(fields)), next))

  def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
    @tailrec def inside(at: Int, acc: List[ToolCall]): Option[(List[ToolCall], Int)] =
      val p = skipWhitespace(text, at)
      if text.startsWith(close, p) then Some((acc.reverse, p + close.length))
      else readInvoke(text, p, tools) match
        case None => None
        case Some((call, next)) => inside(next, call :: acc)
    @tailrec def outer(at: Int, acc: List[ToolCall]): Option[List[ToolCall]] =
      val p = skipWhitespace(text, at)
      if p == text.length then Some(acc)
      else if text.startsWith(open, p) then
        inside(p + open.length, Nil) match
          case None => None
          case Some((calls, next)) => outer(next, acc ++ calls)
      else None
    outer(0, Nil).getOrElse(Nil)
