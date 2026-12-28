package scallama.sampling

/** @param schema the schema it was compiled from; none where any object is allowed */
final class JsonGrammar private (initial: JsonState, val schema: Option[ujson.Value]):
  /** Where a value starts inside other syntax (after a tool call's `"arguments":`), with leading
    * white space allowed.
    */
  def start: JsonState = initial
  /** Where a whole reply is the value: it opens at once, as llama.cpp's `root ::= object` does. */
  def reply: JsonState = initial.unspaced

object JsonGrammar:
  val anyObject: JsonGrammar = new JsonGrammar(JsonState.initial(JsonShape.anyObject), None)

  // Bound the JVM stack during compilation and the persistent stack for untyped containers.
  // Request parsing walks its own schemas and stops at the same bound.
  private[scallama] inline val maxDepth = 64

  def compile(schema: ujson.Value): Either[String, JsonGrammar] =
    JsonSchemas.read(schema).map(s => new JsonGrammar(JsonState.initial(s.shape), Some(schema)))

private[sampling] enum JsonShape:
  case Integer, Decimal, Bool, NullValue
  case AnyValue(levelsLeft: Int)
  case Text(text: JsonText)
  case Literal(first: JsonLiteral)
  case Items(items: JsonItems)
  case Record(record: JsonRecord)
  /** An object whose property names are chosen by the model. */
  case Dictionary(values: JsonItems)
  case Choice(options: Vector[JsonShape])

private[sampling] object JsonShape:
  def any(levels: Int): JsonItems = JsonItems(0, Int.MaxValue, AnyValue(levels))
  val anyObject: JsonShape = Dictionary(any(JsonGrammar.maxDepth - 1))
  val anyArray: JsonShape  = Items(any(JsonGrammar.maxDepth - 1))

/** The items of an array or the values of an object. These and the fields below are compared by
  * identity, so two readings of a text can be found to have met again without comparing the
  * schema.
  */
private[sampling] final class JsonItems(val least: Int, val most: Int, shape: => JsonShape):
  lazy val item: JsonShape = shape

private[sampling] final class JsonField(val name: String, val required: Boolean, value: => JsonShape):
  lazy val shape: JsonShape = value

private[sampling] final class JsonRecord(val fields: Vector[JsonField]):
  /** The names that may come first, in declaration order. */
  lazy val first: JsonFields = fields.foldRight(JsonFields(JsonNames.empty, true)) { (field, later) =>
    // Only optional members preceding the next required member can be skipped.
    val choices = if field.required then JsonNames.empty else later.names
    JsonFields(choices.add(field.name, JsonEnding.Property(field, later)), !field.required && later.canEnd)
  }

private[sampling] final case class JsonFields(names: JsonNames, canEnd: Boolean)

private[sampling] enum JsonEnding:
  case Value
  case Property(field: JsonField, later: JsonFields)
