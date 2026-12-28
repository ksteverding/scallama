package scallama.server

import scala.collection.immutable.VectorMap
import scallama.traverse

/** The tools of the Responses protocol as chat functions. The name the model sees is
  * mapped back to the function, custom tool or namespace tool that the client sent.
  */
private[server] object ResponsesTools:
  extension (obj: ujson.Obj)
    private def get(name: String): Option[ujson.Value] = obj.value.get(name)

  enum Tool:
    case Function(name: String, namespace: Option[String])
    case Custom(name: String, namespace: Option[String])

  final case class Offer(chat: Vector[ujson.Value], table: Map[String, Tool], present: Boolean, choice: Option[ujson.Value])

  /** A tool as shown to the model, and as the client named it. */
  private final case class Shown(chat: ujson.Value, tool: Tool)

  /** @param tools   the tools keyed by the name the model sees, in the order of the request
    * @param dropped the types and names of the tools that this server leaves out
    */
  private final case class Built(tools: VectorMap[String, Shown] = VectorMap.empty, dropped: Set[String] = Set.empty)

  private type Result[A] = Either[Refusal, A]
  private def invalid(message: String): Refusal = Refusal.invalid(message)

  /** Namespace tools are unpacked into their inner functions. The `functions` namespace adds
    * no prefix. The namespace of an MCP server already starts with `mcp__`, so no second
    * `mcp__` is added.
    */
  def joined(namespace: String, name: String): String =
    if namespace == "functions" then name
    else if namespace.startsWith("mcp__") then s"${namespace}__$name"
    else s"mcp__${namespace}__$name"

  def read(obj: ujson.Obj): Result[Offer] =
    for
      first  <- list(obj.get("tools"), "tools")
      later  <- additional(obj)
      lists  =  first.toVector ++ later
      built  <- lists.foldLeft[Result[Built]](Right(Built())) { case (done, (path, items)) =>
        // Codex declares a tool again in a later item when its schema has changed.
        for before <- done; next <- convert(items, path, None, Built()) yield Built(before.tools ++ next.tools, before.dropped ++ next.dropped)
      }
      _      <- Either.cond(built.tools.nonEmpty || built.dropped.isEmpty, (),
        invalid("the request offers only tools this server leaves out, so no tool is left for the model"))
      choice <- choiceField(obj.get("tool_choice").filterNot(_.isNull), built.dropped)
    yield Offer(built.tools.values.map(_.chat).toVector, built.tools.map((name, shown) => name -> shown.tool), lists.nonEmpty, choice)

  private def list(value: Option[ujson.Value], path: String): Result[Option[(String, Seq[ujson.Value])]] =
    value.filterNot(_.isNull) match
      case None                   => Right(None)
      case Some(ujson.Arr(items)) => Right(Some(path -> items.toSeq))
      case Some(_)                => Left(invalid(s"'$path' must be a list"))

  /** The tools of the `additional_tools` items of `input`. Codex sends all of its tools this
    * way for the models it knows, and also the tools that are added during a conversation.
    */
  private def additional(obj: ujson.Obj): Result[Vector[(String, Seq[ujson.Value])]] =
    obj.get("input").flatMap(_.arrOpt).toSeq.flatten.zipWithIndex.collect {
      case (ujson.Obj(item), index) if item.get("type").contains(ujson.Str("additional_tools")) => (item.get("tools"), s"input[$index].tools")
    }.traverse(list).map(_.flatten)

  private def convert(items: Seq[ujson.Value], path: String, namespace: Option[String], before: Built): Result[Built] =
    items.zipWithIndex.foldLeft[Result[Built]](Right(before)) { case (done, (item, index)) =>
      val at = s"$path[$index]"
      for
        built <- done
        tool  <- item.objOpt.map(ujson.Obj(_)).toRight(invalid(s"$at must be an object"))
        kind  <- tool.get("type").flatMap(_.strOpt).toRight(invalid(s"$at.type is required"))
        name  =  tool.get("name").flatMap(_.strOpt)
        next  <- kind match
          case "function"                       => add(functionTool(tool), name, at, Tool.Function(_, namespace), namespace, built)
          case "custom"                         => add(customTool(tool), name, at, Tool.Custom(_, namespace), namespace, built)
          case "namespace" if namespace.isEmpty =>
            for
              space <- name.toRight(invalid(s"$at.name is required for a namespace"))
              inner <- tool.get("tools").flatMap(_.arrOpt).toRight(invalid(s"$at.tools must be a list"))
              all   <- convert(inner.toSeq, s"$at.tools", Some(space), built)
            yield all
          // A tool run by a server (`web_search`), or by a client in a way that no function describes (`local_shell`).
          case _ => Right(built.copy(dropped = built.dropped ++ Set(kind) ++ name))
      yield next
    }

  private def add(fields: ujson.Obj, name: Option[String], path: String, tool: String => Tool, namespace: Option[String], built: Built): Result[Built] =
    for
      own  <- name.toRight(invalid(s"$path needs a name"))
      seen =  namespace.fold(own)(joined(_, own))
      _    <- Either.cond(!built.tools.contains(seen), (), invalid(s"two tools have the same name '$seen'"))
    yield
      val function = ujson.Obj.from(("name" -> ujson.Str(seen)) +: fields.value.toSeq)
      built.copy(tools = built.tools.updated(seen, Shown(ujson.Obj("type" -> "function", "function" -> function), tool(own))))

  private def functionTool(tool: ujson.Obj): ujson.Obj = stated(tool, "description", "parameters", "strict")

  private def customTool(tool: ujson.Obj): ujson.Obj =
    val parameters = ujson.Obj("type" -> "object", "properties" -> ujson.Obj("input" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("input"))
    val description = Some(customDescription(tool)).filter(_.nonEmpty).map(text => "description" -> ujson.Str(text))
    ujson.Obj.from(Seq("parameters" -> parameters) ++ description ++ stated(tool, "strict").value)

  /** The fields that the tool sets. The protocol uses null for a field that is left open. */
  private def stated(tool: ujson.Obj, names: String*): ujson.Obj =
    ujson.Obj.from(names.flatMap(name => tool.get(name).filterNot(_.isNull).map(name -> _)))

  /** A custom tool's grammar goes into its description; the grammar is not enforced. */
  private def customDescription(tool: ujson.Obj): String =
    val description = tool.get("description").flatMap(_.strOpt).getOrElse("")
    val grammar = tool.get("format").flatMap(_.objOpt).flatMap { format =>
      format.get("definition").flatMap(_.strOpt).filter(_.nonEmpty).map { definition =>
        val syntax = format.get("syntax").flatMap(_.strOpt).fold("")(value => s" in $value")
        s"The input follows this grammar$syntax:\n$definition"
      }
    }
    Seq(description, grammar.getOrElse("")).filter(_.nonEmpty).mkString("\n\n")

  /** `RequestParser` decides whether the function is offered. */
  private def choiceField(value: Option[ujson.Value], dropped: Set[String]): Result[Option[ujson.Value]] =
    def leftOut(name: String) = Left(invalid(s"tool_choice names '$name', a tool this server leaves out"))
    value match
      case None                                                   => Right(None)
      case Some(ujson.Str("auto" | "none" | "required"))          => Right(value)
      case Some(ujson.Str(other)) if dropped(other)               => leftOut(other)
      case Some(ujson.Str(other)) =>
        Left(invalid(s"'tool_choice' must be auto, none, required, or name a function or custom tool (got '$other')"))
      case Some(ujson.Obj(fields)) =>
        val name = fields.get("name").flatMap(_.strOpt)
        (fields.get("type").flatMap(_.strOpt), name) match
          case (None, _)                                          => Left(invalid("'tool_choice.type' is required"))
          case (Some(kind), _) if dropped(kind)                   => leftOut(name.getOrElse(kind))
          case (_, Some(own)) if dropped(own)                     => leftOut(own)
          case (Some("function" | "custom"), Some(own)) =>
            val seen = fields.get("namespace").flatMap(_.strOpt).fold(own)(joined(_, own))
            Right(Some(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> seen))))
          case (Some("function" | "custom"), None)                => Left(invalid("'tool_choice.name' is required"))
          case (Some(other), _)                                   => Left(invalid(s"unsupported tool_choice.type '$other'"))
      case Some(_) => Left(invalid("'tool_choice' must be a string or an object"))
