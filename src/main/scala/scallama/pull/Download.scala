package scallama.pull

import PullFailure.*
import java.net.URLEncoder
import java.nio.charset.StandardCharsets.UTF_8
import scala.util.Try

/** The files selected in a single registry manifest or Hub revision. */
private[pull] final case class Download(name: PullName, manifest: Manifest, urls: Map[Digest, String] = Map.empty, card: Option[ujson.Value] = None):
  def split: Boolean = card.isDefined
  def url(digest: Digest): String = urls.getOrElse(digest, name.blobUrl(digest))

private[pull] object Download:
  private val Revision = "[0-9a-f]{40}([0-9a-f]{24})?".r

  /** The parts of a split model and its image or sound encoder, as a registry would list them. The
    * Hub lists a Git object ID as well as the SHA-256 of the file itself. Only the latter checks the
    * bytes received from the download server.
    */
  def split(name: PullName, body: String): Either[PullFailure, Download] =
    val invalid = NotAManifest(name.origin.host)
    for
      card <- Try(ujson.read(body)).toOption.filter(_.objOpt.exists(_.get("siblings").exists(_.arrOpt.isDefined))).toRight(invalid)
      _ <- Either.cond(Seq("private", "gated").forall(key => card.obj.get(key).forall(_ == ujson.False)), (), NotThere(name))
      parts <- Hub.parts(name, card)
      revision <- card.obj.get("sha").flatMap(_.strOpt).filter(Revision.matches).toRight(invalid)
      selected <- Try {
        val files = parts.map(file(_, Manifest.Weights)) ++ Hub.projector(Hub.quantization(name), card).map(file(_, Manifest.Projector))
        val layers = files.map(_.layer)
        require(layers.distinctBy(_.digest).size == layers.size)
        val json = ujson.Obj("layers" -> layers.map(l => ujson.Obj("mediaType" -> l.kind, "digest" -> l.digest.text, "size" -> l.size.toDouble)))
        val urls = files.map(f => f.layer.digest -> s"${name.page}/resolve/$revision/${f.path}").toMap
        Download(name, Manifest(ujson.write(json), layers, layers), urls, Some(card))
      }.toEither.left.map(_ => InvalidParts(name, "each file needs a valid path, byte count and distinct SHA-256 digest"))
    yield selected

  private final case class File(path: String, layer: Layer)

  private def file(entry: ujson.Value, kind: String): File =
    val path = entry("rfilename").str.split("/", -1).map { part =>
      require(part.nonEmpty && part != "." && part != ".." && !part.exists(c => c.isControl || c == '\\'))
      URLEncoder.encode(part, UTF_8).replace("+", "%20")
    }.mkString("/")
    val bytes = entry("size").num
    val lfs = entry("lfs")
    require(bytes > 0 && bytes < (1L << 53).toDouble && bytes.toLong.toDouble == bytes)
    require(lfs.obj.get("size").forall(_.num == bytes))
    val digest = Digest.parse("sha256:" + lfs("sha256").str).getOrElse(throw IllegalArgumentException("invalid SHA-256"))
    File(path, Layer(kind, digest, bytes.toLong))
