package scallama.server

import scala.collection.immutable.VectorMap
import scala.collection.mutable
import scallama.server.JsonFields.{Result, eachObject, refuse}
import scallama.traverse

/** The tools of the Responses protocol as chat functions. The name the model sees is
  * mapped back to the function, custom tool or namespace tool that the client sent.
  */
private[server] object ResponsesTools:
  /** A tool as the client named it. */
  enum Tool:
    case Function(name: String, namespace: Option[String])
    case Custom(name: String, namespace: Option[String])

  /** @param chat  the tools as chat functions; `None` if the request has no list of tools, not even an empty one
    * @param table the client's tools by the names the model sees
    */
  final case class OfferedTools(chat: Option[Vector[ujson.Value]], table: Map[String, Tool], choice: Option[ujson.Value])

  /** A list of tools in the request, not yet read, and where it stands. */
  private final case class ToolList(items: Seq[ujson.Value], path: String)

  /** What becomes of a tool in the request. */
  private enum Entry:
    /** The model sees it as the chat function `function`, named `name`. */
    case Shown(name: String, function: ujson.Obj, tool: Tool)
    /** This server leaves it out. A choice may not name it by any of `names`, its type and its own name. */
    case LeftOut(names: Set[String])

  import Entry.{LeftOut, Shown}

  def read(request: JsonFields): Result[OfferedTools] =
    for
      first <- toolList(request)
      later <- request.objects("input").filter(_.text("type").contains("additional_tools")).traverse(toolList)
      lists   = (first +: later).flatten
      entries <- lists.traverse(list => ListReader().entries(list.items, list.path, namespace = None)).map(_.flatten)
      shown   = entries.collect { case tool: Shown => tool }
      leftOut = entries.collect { case LeftOut(names) => names }.flatten.toSet
      _      <- if shown.isEmpty && leftOut.nonEmpty then refuse("the request offers only tools this server leaves out, so no tool is left for the model")
                else Right(())
      choice <- toolChoice(request, leftOut)
    yield
      // Codex declares a tool again in a later item when its schema has changed. The last one counts.
      val tools = shown.map(tool => tool.name -> tool).to(VectorMap)
      val chat = tools.values.map(tool => ujson.Obj("type" -> "function", "function" -> tool.function))
      OfferedTools(Option.when(lists.nonEmpty)(chat.toVector), tools.transform((_, shown) => shown.tool), choice)

  /** The name the model sees for a tool of a namespace. The `functions` namespace adds no
    * prefix. The namespace of an MCP server already starts with `mcp__`, so no second `mcp__`
    * is added.
    */
  def joined(namespace: String, name: String): String =
    if namespace == "functions" then name
    else if namespace.startsWith("mcp__") then s"${namespace}__$name"
    else s"mcp__${namespace}__$name"

  /** The tools in the field `tools` of the request or of an `additional_tools` item. Codex sends
    * all of its tools in such items for the models it knows, and also the tools that are added
    * during a conversation.
    */
  private def toolList(owner: JsonFields): Result[Option[ToolList]] =
    owner.list("tools").map(_.map(ToolList(_, owner.at("tools"))))

  /** Reads one list of tools, in which a name may stand only once. */
  private final class ListReader:
    // The names of the tools read so far. A namespace shares them with the list it stands in.
    private val seen = mutable.Set.empty[String]

    def entries(tools: Seq[ujson.Value], path: String, namespace: Option[String]): Result[Vector[Entry]] =
      eachObject(tools, path)(entriesOf(_, namespace)).map(_.flatten)

    private def entriesOf(tool: JsonFields, namespace: Option[String]): Result[Vector[Entry]] = tool.text("type") match
      case None                                   => refuse(s"${tool.at("type")} is required")
      case Some("function")                       => shown(tool, functionFields(tool), namespace, Tool.Function(_, namespace))
      case Some("custom")                         => shown(tool, customFields(tool), namespace, Tool.Custom(_, namespace))
      case Some("namespace") if namespace.isEmpty => unpacked(tool)
      // A tool run by a server (`web_search`), or by a client in a way that no function describes (`local_shell`).
      case Some(kind)                             => Right(Vector(LeftOut(Set(kind) ++ tool.text("name"))))

    private def unpacked(namespace: JsonFields): Result[Vector[Entry]] =
      (namespace.text("name"), namespace.raw("tools").flatMap(_.arrOpt)) match
        case (None, _)                 => refuse(s"${namespace.at("name")} is required for a namespace")
        case (_, None)                 => refuse(s"${namespace.at("tools")} must be a list")
        case (Some(name), Some(tools)) => entries(tools.toSeq, namespace.at("tools"), Some(name))

    private def shown(tool: JsonFields, fields: Seq[(String, ujson.Value)], namespace: Option[String], named: String => Tool): Result[Vector[Entry]] =
      tool.text("name").toRight(HttpError.invalid(s"${tool.path} needs a name")).flatMap { own =>
        val name = namespace.fold(own)(joined(_, own))
        if seen.add(name) then Right(Vector(Shown(name, ujson.Obj.from(("name" -> ujson.Str(name)) +: fields), named(own))))
        else refuse(s"two tools have the same name '$name'")
      }

  private def functionFields(tool: JsonFields): Seq[(String, ujson.Value)] = stated(tool, "description", "parameters", "strict")

  /** A custom tool takes free text, so the model sees a function with one string. */
  private def customFields(tool: JsonFields): Seq[(String, ujson.Value)] =
    val parameters = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("input" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("input"))
    val description = Seq(tool.text("description"), grammar(tool)).flatten.filter(_.nonEmpty).mkString("\n\n")
    ("parameters" -> parameters) +: (Option.when(description.nonEmpty)("description" -> ujson.Str(description)).toSeq ++ stated(tool, "strict"))

  /** The fields that the tool sets. The protocol uses null for a field that is left open. */
  private def stated(tool: JsonFields, names: String*): Seq[(String, ujson.Value)] =
    names.flatMap(name => tool.get(name).map(name -> _))

  /** A custom tool's grammar as words for its description. It is not enforced. */
  private def grammar(tool: JsonFields): Option[String] =
    for
      format     <- tool.inner("format")
      definition <- format.text("definition").filter(_.nonEmpty)
    yield s"The input follows this grammar${format.text("syntax").fold("")(syntax => s" in $syntax")}:\n$definition"

  /** `RequestParser` decides whether the function is offered. */
  private def toolChoice(request: JsonFields, leftOut: Set[String]): Result[Option[ujson.Value]] =
    request.get("tool_choice") match
      case None                                          => Right(None)
      case Some(word @ ujson.Str("auto" | "none" | "required")) => Right(Some(word))
      case Some(ujson.Str(name)) if leftOut(name)        => refuseLeftOut(name)
      case Some(ujson.Str(other))                        => refuse(s"'tool_choice' must be auto, none, required, or name a function or custom tool (got '$other')")
      case Some(tool: ujson.Obj)                         => namedChoice(JsonFields(tool, "tool_choice"), leftOut).map(Some(_))
      case Some(_)                                       => refuse("'tool_choice' must be a string or an object")

  private def namedChoice(tool: JsonFields, leftOut: Set[String]): Result[ujson.Value] =
    (tool.text("type"), tool.text("name")) match
      case (None, _)                                => refuse("'tool_choice.type' is required")
      case (Some(kind), name) if leftOut(kind)      => refuseLeftOut(name.getOrElse(kind))
      case (_, Some(name)) if leftOut(name)         => refuseLeftOut(name)
      case (Some("function" | "custom"), Some(own)) =>
        val name = tool.text("namespace").fold(own)(joined(_, own))
        Right(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name)))
      case (Some("function" | "custom"), None)      => refuse("'tool_choice.name' is required")
      case (Some(other), _)                         => refuse(s"unsupported tool_choice.type '$other'")

  private def refuseLeftOut(name: String): Result[Nothing] = refuse(s"tool_choice names '$name', a tool this server leaves out")
