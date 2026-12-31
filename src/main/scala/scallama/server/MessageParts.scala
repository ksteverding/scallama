package scallama.server

import scallama.Preparation
import scallama.tokenizer.{Media, Message}
import JsonFields.{Result, refuse}
import RequestParser.Content

/** Checks the shapes of message parts and the model's support before decoding any attachment.
  * A data URL keeps its original string until the exchange has room for the decoded upload.
  */
private[server] sealed trait MessagePart:
  def decode: Result[Content]

private[server] object MessagePart:
  final case class Words(text: String) extends MessagePart:
    def decode: Result[Content] = Right(Content(Message.plain(text), Nil))

  enum Kind(val field: String):
    case Image extends Kind("image_url")
    case Audio extends Kind("input_audio")
    case Video extends Kind("input_video")
    case VideoUrl extends Kind("video_url")

    def video: Boolean = this == Video || this == VideoUrl

    def media(bytes: Array[Byte]): Media = this match
      case Image            => Media.Image(bytes)
      case Audio            => Media.Audio(bytes)
      case Video | VideoUrl => Media.Video(bytes)

  private val kinds = Kind.values.map(kind => kind.field -> kind).toMap

  sealed trait File extends MessagePart:
    def kind: Kind
    protected def attachment(text: String, from: Int): Result[Content] =
      Preparation.attachment(text, from).left.map(HttpError.invalid).map { bytes =>
        Content(Message.MediaMark, Seq(kind.media(bytes)))
      }

  private final case class Inline(kind: Kind, data: String) extends File:
    def decode: Result[Content] = attachment(data, from = 0)

  private final case class DataUrl(kind: Kind, url: String, base64At: Int) extends File:
    def decode: Result[Content] = attachment(url, base64At)

  /** Tool results may contain domain records with their own type field. A known content type
    * together with its matching payload field identifies a part list. The other entries of that
    * list must also be parts.
    */
  def identifiesList(value: ujson.Value): Boolean =
    value.objOpt.exists { obj =>
      obj.get("type").flatMap(_.strOpt).exists { name =>
        (name == "text" || kinds.contains(name)) && obj.contains(name)
      }
    }

  def videoQuestion(body: Seq[MessagePart]): Boolean = body.collect { case file: File => file.kind } match
    case Seq(kind) if kind.video => body.exists { case Words(text) => !text.isBlank; case _ => false }
    case _ => false

  def read(part: ujson.Value): Result[MessagePart] =
    def field(key: String) = part.objOpt.flatMap(_.get(key))
    field("type").flatMap(_.strOpt) match
      case None => refuse("a content part needs a type")
      case Some("text") => field("text").flatMap(_.strOpt).map(Words(_)).toRight(HttpError.invalid("a text part needs text"))
      case Some(name) => kinds.get(name) match
        case None => refuse(s"unknown content part type '$name'")
        case Some(kind) => field(name).flatMap(file(kind, _)).toRight(HttpError.invalid(
          if kind == Kind.Image then "images must be image_url parts with a base64 data URL or data"
          else s"$name needs base64 data"))

  private def file(kind: Kind, value: ujson.Value): Option[File] =
    def linked(url: String) = Preparation.base64Start(url).map(DataUrl(kind, url, _))
    value match
      case ujson.Str(url) if kind == Kind.Image => linked(url)
      case ujson.Obj(item) =>
        item.get("data").flatMap(_.strOpt).map(Inline(kind, _)).orElse {
          if kind == Kind.Audio then None else item.get("url").flatMap(_.strOpt).flatMap(linked)
        }
      case _ => None
