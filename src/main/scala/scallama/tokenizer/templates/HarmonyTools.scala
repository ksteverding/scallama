package scallama.tokenizer.templates

import scallama.tokenizer.*
import PromptText.*

/** Function declarations are written from the caller's schema. The call name is part of
  * the header, and the payload following the message marker is the arguments object itself.
  */
private[tokenizer] final case class HarmonyTools(recipientFirst: Boolean, source: Option[String] = None) extends ToolSyntax:
  import Harmony.*
  private val prefix = if recipientFirst then " to=functions." else Channel + "commentary to=functions."
  def builtin(name: String): Boolean = !recipientFirst && builtinNames(name)
  def nativePython(name: String): Boolean = builtin(name) && name == "python"
  def recipient(name: String): PromptText = if builtin(name) then caller(name) else pt"functions.$name"
  val markers = Some(Markers(prefix, Call))

  private def namedOpening(name: String, toFirst: Boolean): PromptText =
    val channel = template(Channel + (if builtin(name) then "analysis" else "commentary"))
    val to = template(" to=") ++ recipient(name)
    val format = if nativePython(name) then " code" else if toFirst then " json" else " " + Constrain + "json"
    (if toFirst then to ++ channel else channel ++ to) ++ template(format + Body)

  override def openingParts(function: Option[String], tools: Seq[ujson.Value]): PromptText =
    val names = tools.map(t => ChatTemplate.function(t)("name").str)
    if function.nonEmpty || !names.exists(builtin) then function.fold(template(prefix))(namedOpening(_, recipientFirst))
    else if names.size == 1 then namedOpening(names.head, recipientFirst)
    else if names.forall(builtin) then template(Channel + "analysis to=")
    else template(" to=")

  def parse(text: String, tools: Seq[ujson.Value]): Seq[ToolCall] =
    // A text-only payload has no sampled header or terminator.
    Nil

  private def field(value: ujson.Value, key: String) = value.objOpt.flatMap(_.get(key))
  private def list(value: ujson.Value, key: String) =
    field(value, key).flatMap(_.arrOpt).toSeq.flatMap(_.toSeq)

  private def properties(schema: ujson.Value): Seq[(String, ujson.Value)] =
    val fields = field(schema, "properties").flatMap(_.objOpt).toSeq.flatMap(_.toSeq)
    if recipientFirst then fields else fields.sortBy(_._1)

  private def optional(schema: ujson.Value, name: String): String =
    if recipientFirst && !list(schema, "required").exists(_.strOpt.contains(name)) then "?" else ""

  private def postfixArray(item: PromptText): PromptText =
    if item.text == "object | object" || item.text.length > 50 then template("any[]") else pt"$item[]"

  // The publisher resolves primitive array items before examining their enums. At each
  // outer level its length limit applies to the type the inner level actually rendered.
  private def publisherArray(schema: ujson.Value): PromptText =
    field(schema, "items").fold(template("any[]")) { item =>
      field(item, "type").flatMap(_.strOpt) match
        case Some("string") => template("string[]")
        case Some("integer" | "number") => template("number[]")
        case Some("boolean") => template("boolean[]")
        case _ => postfixArray(publisherType(item))
    }

  private def arrayType(items: ujson.Value): PromptText =
    val inner = ts(items, nested = true)
    if Seq("oneOf", "enum").exists(key => list(items, key).nonEmpty) ||
        list(items, "type").size > 1 || field(items, "nullable").contains(ujson.True) then pt"Array<$inner>"
    else postfixArray(inner)

  // Existing nonempty object declarations keep their layout. An object inside a corrected
  // array or oneOf is printed as the publisher prints a nested type.
  private def objectType(schema: ujson.Value, nested: Boolean): PromptText =
    val fields = properties(schema)
    if fields.isEmpty then template("object")
    else if nested then
      val body = fields.map((name, spec) => pt"$name${template(optional(schema, name))}: \n                ${publisherType(spec)}")
      pt"{\n${body.joined(", ")}}"
    else pt"{ ${fields.map((name, spec) => pt"$name: ${ts(spec)}").joined(", ")} }"

  private def variant(spec: ujson.Value): PromptText =
    val comment = field(spec, "description").flatMap(_.strOpt).filter(_.nonEmpty).fold(empty)(s => pt"// $s")
    val default = field(spec, "default").fold(empty)(v => pt"                    // default: ${PyJson.parts(v)}")
    publisherType(spec) ++ comment ++ default

  // The publisher's macro has no anyOf branch. Its oneOf loop renders each variant,
  // including object variants (a Jinja assignment inside the loop is local to it).
  private def publisherType(schema: ujson.Value): PromptText =
    def nullable(t: PromptText) = if field(schema, "nullable").contains(ujson.True) then pt"$t | null" else t
    val kind = field(schema, "type").flatMap(_.strOpt)
    val types = list(schema, "type")
    val alternatives = list(schema, "oneOf")
    if kind.contains("array") then nullable(publisherArray(schema))
    else if types.nonEmpty then types.flatMap(_.strOpt).map(caller).joined(" | ")
    else if alternatives.nonEmpty then alternatives.map(variant).joined(" | \n")
    else kind match
      case Some("object") => objectType(schema, nested = true)
      case Some("integer" | "number") => template("number")
      case Some("boolean") => template("boolean")
      case Some("string") =>
        val values = list(schema, "enum")
        if values.isEmpty then nullable(template("string")) else values.map(v => pt""""${v.strOpt.getOrElse(v.render())}"""").joined(" | ")
      case _ => template("any")

  private def ts(schema: ujson.Value, nested: Boolean = false): PromptText =
    def named(t: String): PromptText = t match
      case "integer" | "number" => caller("number")
      case "array" if recipientFirst => field(schema, "items").fold(template("any[]"))(arrayType)
      case "array"  => template("any[]")
      case "object" => if recipientFirst then objectType(schema, nested) else template("Record<string, any>")
      case "string" | "boolean" | "null" => caller(t)
      case _ => template("any")
    val types = field(schema, "type").toSeq.flatMap(v => v.arrOpt.fold(Seq(v))(_.toSeq)).flatMap(_.strOpt)
    val oneOf = list(schema, "oneOf")
    val anyOf = list(schema, "anyOf")
    val literals = list(schema, "enum")
    val nestedArray = types == Seq("array") && field(schema, "items").flatMap(field(_, "type")).contains(ujson.Str("array"))
    if recipientFirst && (oneOf.nonEmpty || anyOf.nonEmpty || nestedArray) then publisherType(schema)
    else
      val result =
        if anyOf.nonEmpty then anyOf.map(ts(_, nested)).joined(" | ")
        else if recipientFirst && literals.nonEmpty then literals.map(v => caller(v.render())).joined(" | ")
        else if types.nonEmpty then types.map(named).joined(" | ")
        else template("any")
      if recipientFirst && field(schema, "nullable").contains(ujson.True) && !types.contains("null") then pt"$result | null"
      else result

  private def defaultNote(schema: ujson.Value): PromptText =
    if !recipientFirst then empty else field(schema, "default").fold(empty) { value =>
      val shown = value.strOpt.getOrElse(value.render())
      if list(schema, "enum").nonEmpty then pt", // default: $shown"
      else if list(schema, "oneOf").nonEmpty then pt"// default: $shown"
      else pt", // default: ${PyJson.parts(value)}"
    }

  private def comment(value: ujson.Value, indent: String): PromptText =
    field(value, "description").flatMap(_.strOpt).filter(_.nonEmpty).fold(empty) { text =>
      text.linesIterator.map(line => template(indent + "// ") ++ caller(line) ++ template("\n")).joined()
    }

  def definitions(tools: Seq[ujson.Value]): PromptText = template("# Tools\n\n") ++ namespace("functions", tools)

  def builtinDefinitions(tools: Seq[ujson.Value]): PromptText =
    val names = tools.map(t => ChatTemplate.function(t)("name").str).toSet
    source.flatMap(HarmonyHelp.render(_, names)).map(template).getOrElse {
      val (python, browser) = tools.partition(t => ChatTemplate.function(t)("name").str == "python")
      val sections = Option.when(browser.nonEmpty)(namespace("browser", browser)) ++ python.map { tool =>
        val description = field(ChatTemplate.function(tool), "description").flatMap(_.strOpt).filter(_.nonEmpty)
        template("## python\n\n") ++ description.fold(template("Evaluate Python code and return its output."))(caller)
      }
      template("# Tools\n\n") ++ sections.joined("\n\n")
    }

  private def namespace(name: String, tools: Seq[ujson.Value]): PromptText =
    val entries = tools.map(ChatTemplate.function).map { f =>
      val schema = field(f, "parameters").getOrElse(ujson.Obj())
      val fields = properties(schema).map { (key, value) =>
        val indent = if recipientFirst then "" else "  "
        comment(value, indent) ++ template(indent) ++ pt"$key${template(optional(schema, key))}: ${ts(value)}${defaultNote(value)},"
      }
      val params = if fields.isEmpty then template("()") else pt"(_: {\n${fields.joined("\n")}\n})"
      comment(f, "") ++ pt"type ${f("name").str.stripPrefix(name + ".")} = $params => any;"
    }
    template(s"## $name\n\nnamespace $name {\n\n") ++ entries.joined("\n\n") ++ template(s"\n\n} // namespace $name")
