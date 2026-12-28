package scallama.tokenizer

import java.net.URLDecoder
import java.nio.charset.StandardCharsets.UTF_8
import scala.annotation.tailrec
import scala.util.Try

/** The types that a schema declares for a value, using JSON Schema's names. A union counts
  * however it is written: as a list of types, as alternatives, behind a reference, or as
  * constants.
  */
private[scallama] object DeclaredTypes:
  /** What a reference such as `#/$defs/Address` stands for in `root`, if it is there. */
  def target(root: ujson.Value, reference: String): Option[ujson.Value] =
    Option.when(reference.startsWith("#"))(reference.drop(1)).flatMap { pointer =>
      // The fragment of a URL is percent-encoded, and a plus sign stands for itself there.
      Try(URLDecoder.decode(pointer.replace("+", "%2B"), UTF_8)).toOption
    }.flatMap {
      case ""      => Some(root)
      case pointer => Option.when(pointer.startsWith("/"))(pointer.drop(1).split("/", -1)).flatMap(
        _.foldLeft(Option(root)) { (at, step) =>
          val key = step.replace("~1", "/").replace("~0", "~")
          at.flatMap(v => v.objOpt.flatMap(_.get(key)).orElse(v.arrOpt.flatMap(items => arrayIndex(key).flatMap(items.lift))))
        })
    }

  private def arrayIndex(key: String): Option[Int] =
    val valid = key == "0" || key.nonEmpty && key.head >= '1' && key.head <= '9' && key.forall(c => c >= '0' && c <= '9')
    Option.when(valid)(key).flatMap(_.toIntOption)

  def ofValue(value: ujson.Value): Set[String] = value match
    case _: ujson.Str  => Set("string")
    case _: ujson.Bool => Set("boolean")
    case ujson.Null    => Set("null")
    case _: ujson.Arr  => Set("array")
    case _: ujson.Obj  => Set("object")
    case ujson.Num(n)  => if n.isWhole then Set("integer", "number") else Set("number")

  /** An argument that a call writes as unquoted text. If only a string is declared, the text is
    * the string. Otherwise it is read as JSON. It is a string after all if it is not JSON, or if
    * a string is among the declared types and the parsed value has none of them.
    */
  def read(text: String, declared: Set[String]): Either[BoundedJson.Problem, ujson.Value] =
    if declared == Set("string") then Right(ujson.Str(text))
    else BoundedJson.read(text.trim, BoundedJson.depth) match
      case Right(value) if declared("string") && !ofValue(value).exists(declared) => Right(ujson.Str(text))
      case Left(BoundedJson.Problem.Invalid) => Right(ujson.Str(text))
      case other => other

  /** The schema that a reference at the root leads to in `root`, following a chain of
    * references. If a reference leads to no object, the schema that holds it is kept.
    */
  def dereferenced(root: ujson.Value): ujson.Value =
    @tailrec def go(schema: ujson.Value, seen: Set[String]): ujson.Value =
      schema.objOpt.flatMap(_.get("$ref")).flatMap(_.strOpt).filterNot(seen) match
        case Some(reference) =>
          target(root, reference) match
            case Some(next) if next.objOpt.isDefined => go(next, seen + reference)
            case _                                   => schema
        case None => schema
    go(root, Set.empty)

  /** The types of one property of a function's `parameters`; empty where none is declared. */
  def of(parameters: ujson.Value, property: String): Set[String] =
    dereferenced(parameters).objOpt.flatMap { fields =>
      fields.get("properties") match
        case Some(properties) => properties.objOpt.flatMap(_.get(property))
        case None             => fields.get("additionalProperties")
    }.fold(Set.empty)(collect(parameters, _))

  private def collect(root: ujson.Value, schema: ujson.Value): Set[String] =
    @tailrec def go(todo: List[ujson.Value], followed: Set[String], found: Set[String]): Set[String] = todo match
      case Nil => found
      case spec :: rest =>
        val fields = spec.objOpt.fold(Map.empty[String, ujson.Value])(_.toMap)
        def list(key: String): List[ujson.Value] = fields.get(key).flatMap(_.arrOpt).fold(Nil)(_.toList)
        val declared = fields.get("type").toList.flatMap(t => t.strOpt.toList ++ t.arrOpt.fold(Nil)(_.toList.flatMap(_.strOpt)))
        val reference = fields.get("$ref").flatMap(_.strOpt).filterNot(followed)
        val values = fields.get("const").toList ++ list("enum")
        val constants = values.flatMap(ofValue).toSet
        // Constants narrow the declared types, unless they match none of them. A declared null
        // stays, because many lists forget it, but not where a constant is spelled like a null.
        val told = if declared.isEmpty then constants else declared.toSet.filter(constants) match
          case narrowed if narrowed.isEmpty => declared.toSet
          case narrowed if values.exists(_.strOpt.exists(Set("null", "None"))) => narrowed
          case narrowed => narrowed ++ declared.filter(_ == "null")
        val inner = List("anyOf", "oneOf", "allOf").flatMap(list) ++ reference.flatMap(target(root, _))
        go(inner ::: rest, followed ++ reference, found ++ told)
    go(List(schema), Set.empty, Set.empty)
