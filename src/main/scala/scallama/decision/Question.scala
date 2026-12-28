package scallama.decision

import scallama.traverse

/** What a question can be answered with. */
enum QuestionKind(val id: String):
  /** One of several named options. */
  case Choice extends QuestionKind("choice")

  /** A level on a scale, each level with its description. */
  case Score extends QuestionKind("score")

  /** Yes or no, answered with how likely yes is. */
  case Noul extends QuestionKind("noul")

/** One answer a question allows.
  *
  * @param key         what the answer is called in the reply: the name of a choice, the number
  *                    of a level, `true` or `false`
  * @param description what it means, as text or as any JSON; `ujson.Null` when nothing was said
  */
final case class Alternative(key: String, description: ujson.Value)

/** A question about a state.
  *
  * @param id           its name in the request, under which it is answered
  * @param instructions the question itself, as text or as any JSON; `ujson.Null` where a request
  *                     leaves it out, which few kinds of model accept
  * @param options      what it can be answered with, in the order the model is shown them; for
  *                     yes or no that is `false`, then `true`
  */
final case class Question(id: String, kind: QuestionKind, instructions: ujson.Value, options: Seq[Alternative])

/** Something to decide: a state, as text or as any JSON, and the questions about it. The
  * state may be `ujson.Null`, which few kinds of model accept.
  */
final case class DecisionRequest(state: ujson.Value, questions: Seq[Question], files: Seq[Array[Byte]] = Nil)

/** What a model is shown or played together with a state: how many input rows it takes, and
  * whether they are images (and how many) or a recording.
  */
final case class Seen(rows: Int, images: Int, audio: Boolean)

object Seen:
  val Nothing: Seen = Seen(0, 0, audio = false)

object DecisionRequest:
  /** Fewest and most levels of a scale. */
  private val Levels = 2 to 10

  /** A small request that every kind of model takes, for an engine to read before it has a
    * caller (`Engine.rehearse`).
    */
  val Rehearsal: DecisionRequest = DecisionRequest(
    ujson.Str("The kettle was bought in March and stopped heating in May. The customer has sent the receipt and two photographs, and asks for a new one. " * 3),
    Seq(
      Question("department", QuestionKind.Choice, ujson.Str("Who should handle this?"),
        Seq(Alternative("returns", ujson.Str("Returns and repairs")), Alternative("sales", ujson.Str("Orders and prices")), Alternative("other", ujson.Str("Everything else")))),
      Question("receipt", QuestionKind.Noul, ujson.Str("Is there a receipt?"), Seq(Alternative("false", ujson.Null), Alternative("true", ujson.Null))),
    ))

  /** Reads the body of a `/v1/systemone` request, or says what is wrong with it. */
  def parse(body: ujson.Value): Either[String, DecisionRequest] =
    for
      fields    <- body.objOpt.toRight("request body must be a JSON object")
      state     <- fields.get("state").toRight("\"state\" must be provided")
      asked     <- fields.get("questions").flatMap(_.objOpt).filter(_.nonEmpty).toRight("\"questions\" must be a non-empty object")
      questions <- asked.toSeq.traverse(question(_, _))
      // Images or a recording that go with the state, as data URLs; "images" says the same.
      listed     = Seq("files", "images").flatMap(fields.get).filterNot(_.isNull)
      urls      <- listed.traverse(_.arrOpt.map(_.toSeq).toRight("\"files\" must be an array of data URLs")).map(_.flatten)
      files     <- urls.traverse(url => url.strOpt.toRight("files must contain data URLs").flatMap(data))
    yield DecisionRequest(state, questions, files)

  /** The bytes of a base64 data URL. */
  private def data(url: String): Either[String, Array[Byte]] =
    Option(url.indexOf(scallama.Preparation.Base64Marker)).filter(at => url.startsWith("data:") && at >= 0)
      .toRight("files must contain base64 data URLs").flatMap(at => scallama.Preparation.attachment(url, at + scallama.Preparation.Base64Marker.length))

  private def question(id: String, q: ujson.Value): Either[String, Question] =
    def wrong(what: String) = Left(s"questions.$id: $what")
    q.objOpt match
      case None => wrong("must be an object")
      case Some(fields) =>
        val criteria = fields.get("criteria").filterNot(_.isNull)
        val options: Either[String, (QuestionKind, Seq[Alternative])] = (fields.get("type").flatMap(_.strOpt), criteria) match
          case (Some("choice"), Some(ujson.Obj(named))) if named.nonEmpty =>
            Right((QuestionKind.Choice, named.toSeq.map(Alternative(_, _))))
          case (Some("choice"), _) => wrong("\"criteria\" must be a non-empty object")
          case (Some("score"), Some(ujson.Arr(levels))) if Levels.contains(levels.length) =>
            Right((QuestionKind.Score, levels.toSeq.zipWithIndex.map((description, level) => Alternative(level.toString, description))))
          case (Some("score"), _) => wrong(s"\"criteria\" must be an array of ${Levels.start} to ${Levels.end} levels")
          case (Some("noul"), None | Some(ujson.Obj(_))) =>
            val described = criteria.fold(Map.empty[String, ujson.Value])(_.obj.toMap)
            Right((QuestionKind.Noul, Seq("false", "true").map(key => Alternative(key, described.getOrElse(key, ujson.Null)))))
          case (Some("noul"), _) => wrong("\"criteria\" must be an object")
          case _                 => wrong(s"\"type\" must be one of: ${QuestionKind.values.map(_.id).mkString(", ")}")
        options.map((kind, alternatives) => Question(id, kind, fields.getOrElse("instructions", ujson.Null), alternatives))
