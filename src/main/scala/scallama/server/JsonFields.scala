package scallama.server

import scallama.traverse

/** The fields of one JSON object in a request, and the object's path for error messages.
  *
  * `string`, `boolean`, `fields` and `list` check the type: a field that is absent or `null` is
  * `None`, one of another type is refused by its path. `text` and `objects` skip what does not fit,
  * for parts of a history that the engine passes over.
  *
  * @param path where the object stands in the request, such as `messages[2]`; empty for the request itself
  */
private[server] final case class JsonFields(json: ujson.Obj, path: String = ""):
  import JsonFields.Result

  /** The path of the field `name`. */
  def at(name: String): String = if path.isEmpty then name else s"$path.$name"

  /** The field as it was sent, a `null` included. */
  def raw(name: String): Option[ujson.Value] = json.value.get(name)

  def get(name: String): Option[ujson.Value] = raw(name).filterNot(_.isNull)

  def string(name: String): Result[Option[String]] =
    checked(name, "a string") { case ujson.Str(text) => text }

  def boolean(name: String): Result[Option[Boolean]] =
    checked(name, "a boolean") { case ujson.Bool(value) => value }

  def fields(name: String): Result[Option[JsonFields]] =
    checked(name, "an object") { case value: ujson.Obj => JsonFields(value, at(name)) }

  /** What `read` finds in the object `name`; nothing if the field is absent. */
  def within[A](name: String)(read: JsonFields => Result[Option[A]]): Result[Option[A]] =
    fields(name).flatMap(_.fold(Right(None))(read))

  def list(name: String): Result[Option[Seq[ujson.Value]]] =
    checked(name, "a list") { case ujson.Arr(items) => items.toSeq }

  /** The field if it is a string. */
  def text(name: String): Option[String] = raw(name).flatMap(_.strOpt)

  /** The field if it is an object. */
  def inner(name: String): Option[JsonFields] = raw(name).flatMap(JsonFields.of(_, at(name)))

  /** The objects in the list `name`; none if it is no list. */
  def objects(name: String): Seq[JsonFields] =
    raw(name).flatMap(_.arrOpt).toSeq.flatten.zipWithIndex.flatMap((item, index) => JsonFields.of(item, s"${at(name)}[$index]"))

  private def checked[A](name: String, kind: String)(read: PartialFunction[ujson.Value, A]): Result[Option[A]] =
    get(name) match
      case None        => Right(None)
      case Some(value) => read.lift(value).map(Some(_)).toRight(HttpError.invalid(s"'${at(name)}' must be $kind"))

private[server] object JsonFields:
  type Result[A] = Either[HttpError, A]

  def refuse(message: String): Result[Nothing] = Left(HttpError.invalid(message))

  /** An item of a list, which has to be an object. */
  def required(value: ujson.Value, path: String): Result[JsonFields] =
    of(value, path).toRight(HttpError.invalid(s"$path must be an object"))

  /** Reads the items of a list in order, each of which has to be an object. The first that is
    * refused ends the reading.
    */
  def eachObject[A](items: Iterable[ujson.Value], path: String)(read: JsonFields => Result[A]): Result[Vector[A]] =
    items.zipWithIndex.traverse((item, index) => required(item, s"$path[$index]").flatMap(read))

  /** The whole request. */
  def request(value: ujson.Value): Result[JsonFields] =
    of(value, path = "").toRight(HttpError.invalid("request body must be a JSON object"))

  def of(value: ujson.Value, path: String): Option[JsonFields] = value match
    case fields: ujson.Obj => Some(JsonFields(fields, path))
    case _                 => None
