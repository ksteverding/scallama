package scallama.server

import scallama.tokenizer.{Media, Message}
import RequestParser.{Content, Result}

/** Inspect shapes and model support before decoding any attachment. Data URLs keep
  * their original string until the exchange has room for the decoded upload.
  */
private[server] enum MessagePart:
  case Words(text: String)
  case File(kind: String, text: String, from: Int)

  def decode: Result[Content] = this match
    case Words(text) => Right(Content(Message.plain(text), Nil))
    case File(kind, text, from) =>
      scallama.Preparation.attachment(text, from).left.map(Refusal.invalid).map { bytes =>
        val item = kind match
          case "input_audio" => Media.Audio(bytes)
          case "image_url"   => Media.Image(bytes)
          case _             => Media.Video(bytes)
        Content(Message.MediaMark, Seq(item))
      }

private[server] object MessagePart:
  /** Tool results may contain domain records with their own type field. A known
    * content type with its corresponding payload field identifies a part list, whose other entries must also be parts.
    */
  def identifiesList(value: ujson.Value): Boolean =
    value.objOpt.flatMap(_.get("type")).flatMap(_.strOpt).exists {
      case kind @ ("text" | "image_url" | "input_audio" | "input_video" | "video_url") => value.obj.contains(kind)
      case _ => false
    }

  def videoQuestion(body: Seq[MessagePart]): Boolean = body.collect { case file: File => file.kind } match
    case Seq("input_video" | "video_url") => body.exists { case Words(text) => !text.isBlank; case _ => false }
    case _ => false

  def read(part: ujson.Value): Result[MessagePart] =
    def field(key: String) = part.objOpt.flatMap(_.get(key))
    def data(kind: String, url: String) =
      Option(url.indexOf(scallama.Preparation.Base64Marker)).filter(at => at >= 0 && url.startsWith("data:")).map(at => File(kind, url, at + scallama.Preparation.Base64Marker.length))
    field("type").flatMap(_.strOpt) match
      case Some("text") => field("text").flatMap(_.strOpt).map(Words(_)).toRight(Refusal.invalid("a text part needs text"))
      case Some(kind @ "image_url") =>
        field(kind).flatMap(v => v.strOpt.flatMap(data(kind, _)).orElse(v.objOpt.flatMap { item =>
          item.get("data").flatMap(_.strOpt).map(File(kind, _, 0)).orElse(item.get("url").flatMap(_.strOpt).flatMap(data(kind, _)))
        })).toRight(Refusal.invalid("images must be image_url parts with a base64 data URL or data"))
      case Some(kind @ ("input_audio" | "input_video" | "video_url")) =>
        field(kind).flatMap(_.objOpt).flatMap { item =>
          item.get("data").flatMap(_.strOpt).map(File(kind, _, 0)).orElse {
            Option.unless(kind == "input_audio")(item.get("url").flatMap(_.strOpt).flatMap(data(kind, _))).flatten
          }
        }.toRight(Refusal.invalid(s"$kind needs base64 data"))
      case Some(other) => Left(Refusal.invalid(s"unknown content part type '$other'"))
      case None => Left(Refusal.invalid("a content part needs a type"))
