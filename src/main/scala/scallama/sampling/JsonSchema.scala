package scallama.sampling

import scallama.sequence
import scallama.tokenizer.{DeclaredTypes, HistoryJson}
import scala.annotation.tailrec
import scala.util.Try

/** One position in a schema as it was read. A reference stays a name, because a schema may
  * contain itself. [[JsonSchemas]] knows what the names stand for.
  */
private[sampling] enum JsonSchema:
  case Names(values: Vector[String])
  /** Numbers, `true` and `false`, as JSON writes them. */
  case Constants(spellings: Vector[String])
  case Scalar(shape: JsonShape)
  case Text(least: Int, most: Int)
  /** A schema that says nothing about the value. */
  case Anything
  case Items(item: JsonSchema, least: Int, most: Int)
  /** An object whose names are chosen by the model, all with values of one schema. */
  case Dictionary(value: JsonSchema)
  case Record(members: Vector[JsonMember])
  /** @param path where it sits, for an error message
    * @param apart whether a value may fit only one of the options (`oneOf`)
    */
  case AnyOf(options: Vector[JsonSchema], path: String, apart: Boolean)
  case Reference(target: String, path: String)

private[sampling] final case class JsonMember(name: String, schema: JsonSchema, required: Boolean)

/** Reads the subset of JSON Schema that a grammar can enforce on a model. A keyword that
  * restricts a value and is not enforced is refused by name. A keyword that only describes the
  * value is let through.
  *
  * @param root     the document that references point into
  * @param reserved text that the caller's notation cannot spell in a key or a fixed string
  */
private[sampling] final class JsonSchemaReader(root: ujson.Value, reserved: Option[String]):
  import JsonSchemaReader.*
  import JsonSchema.*

  def read(schema: ujson.Value, path: String, depth: Int = 1): Result[JsonSchema] =
    for
      _ <- Either.cond(depth <= JsonGrammar.maxDepth, (), s"$path exceeds the maximum schema depth of ${JsonGrammar.maxDepth}")
      fields <- schema.objOpt.toRight(s"$path must be a schema object").map(_.toMap)
      _ <- texts.find(k => fields.get(k).exists(_.strOpt.isEmpty)).map(k => s"$path.$k must be a string").toLeft(())
      _ <- Either.cond(depth == 1 && path == "$" || !fields.contains("$id"), (), s"$path.$$id is supported only at the root")
      own = fields -- annotations
      result <- combiners.find(own.contains) match
        case Some(key) =>
          val beside = if key == "oneOf" then Set(key, "discriminator") else Set(key)
          own.keysIterator.find(!beside(_)).map(k => s"$path.$k is unsupported beside $key").toLeft(())
            .flatMap(_ => combined(key, own(key), path, depth))
        case None => own.get("const").map(v => ("const", Seq(v))).orElse(own.get("enum").map(v => ("enum", v.arrOpt.fold(Nil)(_.toSeq)))) match
          case Some((key, values)) =>
            own.keysIterator.find(k => k != key && k != "type").map(k => s"$path.$k is unsupported beside $key").toLeft(())
              .flatMap(_ => constants(values, own.get("type"), s"$path.$key", path))
          case None if own.isEmpty => Right(Anything)
          case None => typed(own, path, depth)
    yield result

  private def combined(key: String, value: ujson.Value, path: String, depth: Int): Result[JsonSchema] =
    if key == "$ref" then
      value.strOpt.filter(_.startsWith("#")).toRight(s"$path.$$ref must point into the schema itself, as #/$$defs/Name does").map(Reference(_, path))
    else
      for
        schemas <- value.arrOpt.filter(_.nonEmpty).toRight(s"$path.$key must be a list of schemas")
        _       <- Either.cond(key != "allOf" || schemas.size == 1, (), s"$path.allOf is supported with a single schema only")
        options <- schemas.toVector.zipWithIndex.map((s, i) => read(s, s"$path.$key[$i]", depth + 1)).sequence
      yield AnyOf(options.toVector, s"$path.$key", key == "oneOf")

  private def types(declared: ujson.Value, path: String): Result[Seq[String]] =
    val names = declared.strOpt.map(Seq(_)).orElse(declared.arrOpt.map(_.toSeq.flatMap(_.strOpt)).filter(_.size == declared.arr.size)).getOrElse(Nil)
    if names.isEmpty then Left(s"$path.type must be a type or a list of types")
    else names.find(!keywords.contains(_)).map(other => s"$path.type '$other' is unsupported").toLeft(names.distinct)

  private def typed(fields: Map[String, ujson.Value], path: String, depth: Int): Result[JsonSchema] =
    for
      declared <- fields.get("type").toRight(s"$path needs a type beside ${fields.keysIterator.mkString(", ")}")
      names    <- types(declared, path)
      allowed   = names.flatMap(keywords).toSet + "type"
      _        <- fields.keysIterator.find(!allowed(_)).map(k => s"$path.$k is unsupported for ${names.mkString(" or ")}").toLeft(())
      options  <- names.map {
        case "boolean" => Right(Scalar(JsonShape.Bool))
        case "null"    => Right(Scalar(JsonShape.NullValue))
        case "string"  => span(fields, "minLength", "maxLength", path).map((least, most) => Text(least, most))
        case "array"   =>
          for
            items <- fields.get("items").toRight(s"$path.items is required")
            item  <- read(items, s"$path.items", depth + 1)
            span  <- span(fields, "minItems", "maxItems", path)
          yield Items(item, span(0), span(1))
        case "object"  => if fields.contains("properties") then record(fields, path, depth) else dictionary(fields, path, depth)
        case number    => numeric(fields, number == "integer", path)
      }.sequence
    yield options match
      case Seq(only) => only
      case several   => AnyOf(several.toVector, s"$path.type", apart = false)

  private def numeric(fields: Map[String, ujson.Value], integer: Boolean, path: String): Result[JsonSchema] =
    def bound(key: String, open: Boolean): Result[Seq[BoundedNumber.Bound]] =
      fields.get(key).toSeq.map(v => decimal(v).toRight(s"$path.$key must be a number").map(BoundedNumber.Bound(_, open))).sequence
    for
      least <- Seq(bound("minimum", open = false), bound("exclusiveMinimum", open = true)).sequence.map(_.flatten)
      most  <- Seq(bound("maximum", open = false), bound("exclusiveMaximum", open = true)).sequence.map(_.flatten)
      shape <- if least.isEmpty && most.isEmpty then Right(if integer then JsonShape.Integer else JsonShape.Decimal)
        else BoundedNumber(integer, least, most).toRight(s"$path leaves no number between its minimum and maximum").map(JsonShape.Literal(_))
    yield Scalar(shape)

  private def constants(values: Seq[ujson.Value], declared: Option[ujson.Value], path: String, owner: String): Result[JsonSchema] =
    for
      _     <- Either.cond(values.nonEmpty, (), s"$path must have at least one value")
      names <- declared.fold(Right(Nil))(types(_, owner))
      _     <- Either.cond(values.forall(v => v.objOpt.isEmpty && v.arrOpt.isEmpty), (), s"$path supports strings, numbers, true, false and null only")
      fitting = values.filter(v => declared.isEmpty || DeclaredTypes.ofValue(v).exists(names.contains))
      _     <- Either.cond(fitting.nonEmpty, (), s"$path has no value of the declared type")
      words <- fitting.flatMap(_.strOpt).map(spellable(_, path)).sequence
      _     <- Either.cond(fitting.forall(v => v.numOpt.isEmpty || decimal(v).isDefined), (), s"$path has a number that is out of range")
    yield
      val others  = fitting.filter(v => v.numOpt.isDefined || v.boolOpt.isDefined).map(HistoryJson.compact)
      val options = Vector(Names(words.toVector)).filter(_ => words.nonEmpty) ++ Vector(Constants(others.toVector)).filter(_ => others.nonEmpty) ++
        Vector(Scalar(JsonShape.NullValue)).filter(_ => fitting.exists(_.isNull))
      options match
        case Vector(only) => only
        case several      => AnyOf(several, path, apart = false)

  private def requiredNames(fields: Map[String, ujson.Value], path: String): Result[Vector[String]] =
    for
      listed <- fields.getOrElse("required", ujson.Arr()).arrOpt.toRight(s"$path.required must be an array of strings")
      names   = listed.toVector.flatMap(_.strOpt)
      _      <- Either.cond(names.size == listed.size, (), s"$path.required must contain only strings")
    yield names

  private def record(fields: Map[String, ujson.Value], path: String, depth: Int): Result[JsonSchema] =
    for
      _ <- Either.cond(fields.get("additionalProperties").forall(_ == ujson.Bool(false)), (),
        s"$path.additionalProperties only supports false beside properties")
      _ <- Either.cond(!fields.contains("propertyNames"), (), s"$path.propertyNames is unsupported beside properties")
      properties <- fields("properties").objOpt.toRight(s"$path.properties must be an object")
      required <- requiredNames(fields, path)
      needed = required.toSet
      _ <- Either.cond(needed.size == required.size, (), s"$path.required contains duplicate names")
      _ <- required.find(k => !properties.contains(k)).map(k => s"$path.required names unknown property '$k'").toLeft(())
      members <- properties.toVector.map { (name, schema) =>
        for
          _     <- spellable(name, s"$path.properties.$name")
          value <- read(schema, s"$path.properties.$name", depth + 1)
        yield JsonMember(name, value, needed(name))
      }.sequence
    yield Record(members.toVector)

  /** An object that declares no properties. It allows any object, unless `additionalProperties`
    * sets more.
    */
  private def dictionary(fields: Map[String, ujson.Value], path: String, depth: Int): Result[JsonSchema] =
    for
      _ <- Either.cond(fields.get("propertyNames").forall(_ == ujson.Obj("type" -> "string")), (), s"$path.propertyNames supports any string only")
      required <- requiredNames(fields, path)
      _ <- required.headOption.map(k => s"$path.required names unknown property '$k'").toLeft(())
      result <- fields.get("additionalProperties") match
        case Some(ujson.False)       => Right(Record(Vector.empty))
        case None | Some(ujson.True) => Right(Dictionary(Anything))
        case Some(value)             => read(value, s"$path.additionalProperties", depth + 1).map(Dictionary(_))
    yield result

  private def spellable(text: String, path: String): Result[String] =
    if text.codePoints().anyMatch(cp => cp >= 0xd800 && cp <= 0xdfff) then Left(s"$path contains an unpaired surrogate")
    else reserved.filter(text.contains).map(mark => s"$path contains the reserved delimiter $mark").toLeft(text)

  /** What each reference reached from `schema` resolves to, each read once. */
  def definitions(schema: JsonSchema): Result[Map[String, JsonSchema]] =
    @tailrec def gather(todo: List[Reference], known: Map[String, JsonSchema]): Result[Map[String, JsonSchema]] = todo match
      case Nil => Right(known)
      case Reference(target, _) :: rest if known.contains(target) => gather(rest, known)
      case Reference(target, path) :: rest =>
        DeclaredTypes.target(root, target).toRight(s"$path.$$ref names nothing in the schema: $target")
          .flatMap(read(_, "$" + target.drop(1).replace('/', '.'))) match
          case Left(problem) => Left(problem)
          case Right(found)  => gather(references(found) ::: rest, known.updated(target, found))
    gather(references(schema), Map.empty)

private[sampling] object JsonSchemaReader:
  type Result[A] = Either[String, A]

  private val texts = Set("title", "description", "format")
  private val combiners = Seq("$ref", "anyOf", "oneOf", "allOf")

  /** Keywords that describe a value and, by the specification, do not restrict it. `format` and
    * the content keywords are hints there too. docs/server-reference.md tells users that they are not
    * enforced.
    */
  private val annotations = texts ++ Set("default", "examples", "deprecated", "readOnly", "writeOnly", "$comment",
    "contentEncoding", "contentMediaType", "$schema", "$id", "$defs", "definitions")
  private val bounds = Set("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
  private val keywords = Map("string" -> Set("minLength", "maxLength"), "integer" -> bounds, "number" -> bounds,
    "array" -> Set("items", "minItems", "maxItems"), "object" -> Set("properties", "required", "additionalProperties", "propertyNames"),
    "boolean" -> Set.empty[String], "null" -> Set.empty[String])

  private def decimal(value: ujson.Value): Option[BigDecimal] =
    value.numOpt.flatMap(_ => Try(BigDecimal(HistoryJson.compact(value))).toOption)

  private def span(fields: Map[String, ujson.Value], least: String, most: String, path: String): Result[(Int, Int)] =
    def count(key: String, missing: Int): Result[Int] = fields.get(key).fold(Right(missing))(
      _.numOpt.filter(n => n.isWhole && n >= 0).map(_.toInt).toRight(s"$path.$key must be a whole number of at least 0"))
    for
      from <- count(least, 0)
      to   <- count(most, Int.MaxValue)
      _    <- Either.cond(from <= to, (), s"$path.$least is greater than $most")
    yield (from, to)

  private def references(schema: JsonSchema): List[JsonSchema.Reference] = schema match
    case r: JsonSchema.Reference        => List(r)
    case JsonSchema.Items(item, _, _)   => references(item)
    case JsonSchema.Dictionary(value)   => references(value)
    case JsonSchema.Record(members)     => members.iterator.flatMap(m => references(m.schema)).toList
    case JsonSchema.AnyOf(options, _, _) => options.iterator.flatMap(references).toList
    case _                              => Nil
