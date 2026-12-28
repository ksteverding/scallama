package scallama.tokenizer.templates

import scallama.tokenizer.*

/** Calls of the Muse Glimmer format: one `<atem:invoke>` per message with `<atem:parameter>`
  * elements whose text is read as the type the offered function declares.
  */
private[tokenizer] object MuseGlimmerTools extends ToolSyntax:
  import MuseGlimmer.{Message, escHeader, escAttr}

  private val open = "<atem:function_calls>"
  private val close = "</atem:function_calls>"
  private val invokeOpen = "<atem:invoke name=\""
  private val invokeEnd = "</atem:invoke>"
  private val paramOpen = "<atem:parameter name=\""
  private val paramEnd = "</atem:parameter>"

  val markers: Option[Markers[String]] = Some(Markers(open, close))

  def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
    val out = PromptBuilder()
    out ++= " to="
    function.foreach { name =>
      out.call(escHeader(name))
      out ++= s"$Message$open\n$invokeOpen"
      out.call(escAttr(name))
      out ++= "\">\n"
    }
    out.text

  private def unescapeAttr(value: String): String =
    value.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")

  private def value(raw: String, declared: Set[String]): Option[ujson.Value] =
    BoundedJson.atDepth(BoundedJson.depth) {
      DeclaredTypes.read(raw, declared) match
        case Right(parsed) => Some(parsed)
        case Left(_: BoundedJson.Problem.TooDeep) => None
        case Left(_) => Some(ujson.Str(raw))
    }

  /** The name in an opening tag that begins with `tag`, up to the quote before the name. */
  private def named(tag: String, from: TextCursor): Option[(String, TextCursor)] =
    for
      start        <- from.past(tag)
      (name, rest) <- start.upTo("\"")
      inside       <- rest.skipSpace.past(">")
    yield (unescapeAttr(name), inside)

  private def invoke(from: TextCursor, tools: Seq[ujson.Value]): Option[(ToolCall, TextCursor)] =
    for
      (name, inside) <- named(invokeOpen, from)
      offered = tools.iterator.flatMap(ChatTemplate.functionObject).find(field(_, "name").flatMap(_.strOpt).contains(name))
      schema  = offered.flatMap(field(_, "parameters"))
      (fields, rest) <- inside.repeated(_.past(invokeEnd))(parameter(_, schema))
    yield (ToolCall(name, ujson.Obj.from(fields)), rest)

  private def parameter(from: TextCursor, schema: Option[ujson.Value]): Option[((String, ujson.Value), TextCursor)] =
    for
      (key, inside) <- named(paramOpen, from)
      (raw, rest)   <- inside.upTo(paramEnd)
      parsed        <- value(raw, schema.fold(Set.empty)(DeclaredTypes.of(_, key)))
    yield (key -> parsed, rest)

  /** The calls of all blocks in `text`; none if any part of it is not of the format. */
  def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
    def block(from: TextCursor) = from.past(open).flatMap(_.repeated(_.past(close))(invoke(_, tools)))
    TextCursor(text).repeated(_.end)(block).fold(Nil)((blocks, _) => blocks.flatten)
