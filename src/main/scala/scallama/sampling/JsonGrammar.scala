package scallama.sampling

import scallama.sequence
import scala.annotation.tailrec
import scala.collection.immutable.TreeMap

final class JsonGrammar private (initial: JsonState):
  /** Where a value starts inside other syntax (after a tool call's `"arguments":`), white space first. */
  def start: JsonState = initial
  /** Where a whole reply is the value: it opens at once, as llama.cpp's `root ::= object` does. */
  def reply: JsonState = initial.unspaced

object JsonGrammar:
  val anyObject: JsonGrammar = new JsonGrammar(JsonState.initial(JsonShape.OpenObject))

  // Bound the JVM stack during compilation and the persistent stack for untyped containers.
  // Request parsing walks schemas of its own and stops at the same bound.
  private[scallama] val maxDepth = 64
  private val annotations = Set("title", "description")
  private val keywords = Map("string" -> Set("enum"), "array" -> Set("items"),
    "object" -> Set("properties", "required", "additionalProperties"))

  def compile(schema: ujson.Value): Either[String, JsonGrammar] =
    compileShape(schema).map(s => new JsonGrammar(JsonState.initial(s)))

  private[sampling] def compileShape(schema: ujson.Value): Either[String, JsonShape] = shape(schema, "$", 1)

  private def shape(schema: ujson.Value, path: String, depth: Int): Either[String, JsonShape] =
    for
      _ <- Either.cond(depth <= maxDepth, (), s"$path exceeds the maximum schema depth of $maxDepth")
      fields <- schema.objOpt.toRight(s"$path must be a schema object")
      _ <- annotations.find(k => fields.get(k).exists(_.strOpt.isEmpty)).toLeft(()).left.map(k => s"$path.$k must be a string")
      name <- fields.get("type") match
        case Some(ujson.Str(name))           => Right(name)
        case None if fields.contains("enum") => Right("string")
        case None if fields.nonEmpty         => Left(s"$path only supports enum without type, found ${fields.keysIterator.mkString(", ")}")
        case _                               => Left(s"$path.type must name a single type")
      allowed = keywords.getOrElse(name, Set.empty[String]) ++ annotations + "type"
      _ <- fields.keysIterator.find(k => !allowed(k)).toLeft(()).left.map(k => s"$path.$k is unsupported for $name")
      result <- name match
        case "integer" => Right(JsonShape.Integer)
        case "boolean" => Right(JsonShape.Bool)
        case "null"    => Right(JsonShape.NullValue)
        case "string"  => fields.get("enum") match
          case None         => Right(JsonShape.Text(None))
          case Some(values) => enumeration(values, s"$path.enum")
        case "array" =>
          fields.get("items").toRight(s"$path.items is required").flatMap(shape(_, s"$path.items", depth + 1)).map(JsonShape.Items(_))
        case "object" => record(fields.toMap, path, depth)
        case other    => Left(s"$path.type '$other' is unsupported")
    yield result

  private def enumeration(values: ujson.Value, path: String): Either[String, JsonShape] =
    for
      names <- strings(values, path)
      _     <- Either.cond(names.nonEmpty, (), s"$path must have at least one string")
    yield JsonShape.Text(Some(names.foldLeft(JsonNames.empty)((trie, name) => trie.add(name, JsonEnding.Value))))

  private def record(fields: Map[String, ujson.Value], path: String, depth: Int): Either[String, JsonShape] =
    for
      _ <- Either.cond(fields.get("additionalProperties").forall(_ == ujson.Bool(false)), (),
        s"$path.additionalProperties only supports false")
      properties <- fields.get("properties") match
        case Some(ujson.Obj(props)) => Right(props)
        case None if fields.contains("additionalProperties") => Right(ujson.Obj().obj)
        case _ => Left(s"$path.properties must be an object")
      required <- strings(fields.getOrElse("required", ujson.Arr()), s"$path.required")
      needed = required.toSet
      _ <- Either.cond(needed.size == required.size, (), s"$path.required contains duplicate names")
      _ <- required.find(k => !properties.contains(k)).toLeft(()).left.map(k => s"$path.required names unknown property '$k'")
      members <- properties.toVector.map { (name, schema) =>
        for
          _     <- validString(name, s"$path.properties")
          value <- shape(schema, s"$path.properties.$name", depth + 1)
        yield (name, value)
      }.sequence
    yield JsonShape.Record(members.foldRight(JsonFields(JsonNames.empty, true)) { case ((name, value), later) =>
      // Only optional members preceding the next required member can be skipped.
      val choices = if needed(name) then JsonNames.empty else later.names
      JsonFields(choices.add(name, JsonEnding.Property(value, later)), !needed(name) && later.canEnd)
    })

  private def strings(value: ujson.Value, path: String): Either[String, Seq[String]] =
    value.arrOpt.toRight(s"$path must be an array of strings").flatMap { values =>
      values.toVector.map(_.strOpt.toRight(s"$path must contain only strings").flatMap(validString(_, path))).sequence
    }

  private def validString(text: String, path: String): Either[String, String] =
    Either.cond(text.codePoints().noneMatch(cp => cp >= 0xd800 && cp <= 0xdfff), text, s"$path contains an unpaired surrogate")

private[sampling] enum JsonShape:
  case Integer, Decimal, Bool, NullValue, OpenObject
  case AnyValue(levelsLeft: Int)
  case Text(names: Option[JsonNames])
  case Items(item: JsonShape)
  case Record(fields: JsonFields)

private[sampling] final case class JsonFields(names: JsonNames, canEnd: Boolean)

private[sampling] enum JsonEnding:
  case Value
  case Property(shape: JsonShape, later: JsonFields)

/** The same trie matches decoded enum strings and chooses the continuation after a property name. */
private[sampling] final case class JsonNames(end: Option[JsonEnding], next: TreeMap[Int, JsonNames]):
  def permits(low: Int, high: Int): Boolean = next.minAfter(low).exists(_._1 <= high)

  def add(text: String, ending: JsonEnding): JsonNames =
    @tailrec
    def descend(at: JsonNames, index: Int, parents: List[(JsonNames, Int)]): JsonNames =
      if index == text.length then
        parents.foldLeft(at.copy(end = Some(ending))) { case (child, (parent, cp)) =>
          parent.copy(next = parent.next.updated(cp, child))
        }
      else
        val cp = text.codePointAt(index)
        descend(at.next.getOrElse(cp, JsonNames.empty), index + Character.charCount(cp), (at, cp) :: parents)
    descend(this, 0, Nil)

private[sampling] object JsonNames:
  val empty: JsonNames = JsonNames(None, TreeMap.empty)
