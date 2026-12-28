package scallama.sampling

import JsonSchema.*
import scala.annotation.tailrec

/** A schema with what its references stand for. Every position in it has a value that a model
  * can finish within the depth that a grammar allows.
  */
private[sampling] final class JsonSchemas private (root: JsonSchema, definitions: Map[String, JsonSchema]):
  import JsonSchemas.*

  /** The schemas that a value here may follow, with alternatives and references resolved. */
  def options(schema: JsonSchema): Vector[JsonSchema] = reach(schema, 0).flatten.toVector

  /** The members of a schema that is one object. */
  def members: Option[Vector[JsonMember]] = options(root) match
    case Vector(Record(members)) => Some(members)
    case _                       => None

  /** The value schema of a schema that is one dictionary. */
  def dictionary: Option[JsonSchema] = options(root) match
    case Vector(Dictionary(value)) => Some(value)
    case _                          => None

  def shape: JsonShape = shape(root, JsonGrammar.maxDepth)

  /** None stands for a reference that never reaches a schema of its own. */
  private def reach(schema: JsonSchema, hops: Int): Iterator[Option[JsonSchema]] = schema match
    case _ if hops > JsonGrammar.maxDepth => Iterator.single(None)
    case AnyOf(options, _, _)             => options.iterator.flatMap(reach(_, hops + 1))
    case Reference(target, _)             => reach(definitions(target), hops + 1)
    case own                              => Iterator.single(Some(own))

  /** The levels of nesting that the shortest value takes; one more than allowed when none ends. */
  private def height(schema: JsonSchema, known: Map[String, Int]): Int = schema match
    case Reference(target, _)  => known(target)
    case AnyOf(options, _, _)  => options.iterator.map(height(_, known)).min
    case Items(item, least, _) => if least == 0 then 1 else (1 + height(item, known)).min(endless)
    case Dictionary(_)         => 1
    case Record(members)       => (1 + members.iterator.filter(_.required).map(m => height(m.schema, known)).maxOption.getOrElse(0)).min(endless)
    case _                     => 0

  private lazy val heights: Map[String, Int] =
    @tailrec def settle(known: Map[String, Int]): Map[String, Int] =
      val next = definitions.map((name, schema) => name -> height(schema, known))
      if next == known then known else settle(next)
    settle(definitions.map((name, _) => name -> endless))

  private def fits(schema: JsonSchema, levels: Int): Boolean = height(schema, heights) <= levels

  /** What a value may be with this many levels of nesting left. An option or an optional member
    * that can no longer be finished is left out. Members and items are worked out when the text
    * arrives at them. A schema that contains itself has no last level except the allowed one.
    */
  private def shape(schema: JsonSchema, levels: Int): JsonShape =
    options(schema).filter(fits(_, levels)).map {
      case Names(values)            => JsonShape.Text(values.foldLeft(JsonNames.empty)(_.add(_, JsonEnding.Value)))
      case Constants(spellings)     => JsonShape.Literal(JsonLiteral.among(spellings))
      case Text(0, Int.MaxValue)    => JsonShape.Text(JsonText.Free)
      case Text(least, most)        => JsonShape.Text(JsonText.Sized(least, most))
      case Items(item, least, most) => JsonShape.Items(JsonItems(least, most, shape(item, levels - 1)))
      case Record(members)          =>
        JsonShape.Record(JsonRecord(members.filter(m => m.required || fits(m.schema, levels - 1))
          .map(m => JsonField(m.name, m.required, shape(m.schema, levels - 1)))))
      case Dictionary(value) if fits(value, levels - 1) => JsonShape.Dictionary(JsonItems(0, Int.MaxValue, shape(value, levels - 1)))
      case Dictionary(_)            => JsonShape.Record(JsonRecord(Vector.empty))
      case Anything                 => JsonShape.AnyValue(levels)
      case Scalar(own)              => own
      case AnyOf(_, _, _) | Reference(_, _) => JsonShape.Choice(Vector.empty) // `options` has none of these.
    } match
      case Vector(only) => only
      case several      => JsonShape.Choice(several)

  /** Whether no value can follow both schemas, judging by their types, their constants and the
    * constant members that both require.
    */
  private def apart(a: JsonSchema, b: JsonSchema, inMember: Boolean = false): Boolean =
    options(a).forall(x => options(b).forall(y => (x, y) match
      case (Names(these), Names(those))         => these.intersect(those).isEmpty
      case (Constants(these), Constants(those)) => these.intersect(those).isEmpty
      case (Record(these), Record(those)) => !inMember && these.exists(m => m.required &&
        those.exists(n => n.required && n.name == m.name && apart(m.schema, n.schema, inMember = true)))
      case _ => kinds(x).intersect(kinds(y)).isEmpty))

  /** The first complaint about `schema` or a position inside it, without following references. */
  private def first(schema: JsonSchema)(complaint: JsonSchema => Option[String]): Option[String] =
    val inner = schema match
      case Items(item, _, _)    => Iterator.single(item)
      case Dictionary(value)    => Iterator.single(value)
      case Record(members)      => members.iterator.map(_.schema)
      case AnyOf(options, _, _) => options.iterator
      case _                    => Iterator.empty
    complaint(schema).orElse(inner.flatMap(first(_)(complaint)).nextOption())

  private def tangled(schema: JsonSchema): Option[String] =
    val place = schema match
      case AnyOf(_, path, _)  => Some(path)
      case Reference(_, path) => Some(s"$path.$$ref")
      case _                  => None
    place.flatMap { path =>
      val reached = reach(schema, 0).take(mostOptions + 1).toVector
      if reached.contains(None) then Some(s"$path leads back to itself, or through more than ${JsonGrammar.maxDepth} references, with no object or array in between")
      else Option.when(reached.size > mostOptions)(s"$path has more than $mostOptions alternatives")
    }

  private def overlapping(schema: JsonSchema): Option[String] = schema match
    case AnyOf(options, path, true) if options.combinations(2).exists(pair => !apart(pair(0), pair(1))) =>
      Some(s"$path needs alternatives that exclude each other, by their type or by a required constant property; use anyOf")
    case _ => None

private[sampling] object JsonSchemas:
  /** The limit on alternatives at one position, and on those that a grammar follows at once. */
  val mostOptions = 64
  private val endless = JsonGrammar.maxDepth + 1

  private def kinds(schema: JsonSchema): Set[String] = schema match
    case Names(_) | Text(_, _)       => Set("string")
    case Constants(_)                => Set("number", "boolean")
    case Scalar(JsonShape.Bool)      => Set("boolean")
    case Scalar(JsonShape.NullValue) => Set("null")
    case Items(_, _, _)              => Set("array")
    case Record(_) | Dictionary(_)   => Set("object")
    case Anything                    => Set("string", "number", "boolean", "null", "array", "object")
    case _                           => Set("number")

  def read(schema: ujson.Value, reserved: Option[String] = None): Either[String, JsonSchemas] =
    val reader = JsonSchemaReader(schema, reserved)
    for
      root        <- reader.read(schema, "$")
      definitions <- reader.definitions(root)
      schemas      = new JsonSchemas(root, definitions)
      places       = root +: definitions.values.toVector
      _           <- places.iterator.flatMap(schemas.first(_)(schemas.tangled)).nextOption().toLeft(())
      _           <- places.iterator.flatMap(schemas.first(_)(schemas.overlapping)).nextOption().toLeft(())
      _           <- Either.cond(schemas.fits(root, JsonGrammar.maxDepth), (), s"$$ has no value that ends within the maximum depth of ${JsonGrammar.maxDepth}")
    yield schemas
