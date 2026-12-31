package scallama.pull

import java.nio.file.{Files, Path}
import java.security.MessageDigest
import java.util.HexFormat
import scala.util.{Try, Using}

/** The SHA-256 digest that a registry names a file by, written as the registry writes it:
  * `sha256:` followed by 64 hexadecimal digits. Nothing else is a digest, so a digest can be
  * used as a file's name in the store.
  */
opaque type Digest = String

object Digest:
  private val Form = "sha256:[0-9a-f]{64}".r

  // Copy and check a blob in bounded reads, however large the file is.
  // The buffer size is chosen, not measured.
  private[pull] inline val BlobBufferBytes = 1 << 20

  def parse(text: String): Option[Digest] = Option.when(Form.matches(text))(text)

  /** The digest of a file's contents. */
  def of(file: Path): Digest =
    val sum    = MessageDigest.getInstance("SHA-256")
    val buffer = new Array[Byte](BlobBufferBytes)
    Using.resource(Files.newInputStream(file))(in => Iterator.continually(in.read(buffer)).takeWhile(_ >= 0).foreach(sum.update(buffer, 0, _)))
    s"sha256:${HexFormat.of().formatHex(sum.digest())}"

  extension (digest: Digest)
    /** The digest as the registry writes it. */
    def text: String = digest

    /** The name of its file among a store's blobs. */
    def file: String = digest.replace(':', '-')

/** A file of a model: its kind, its digest and its size. */
final case class Layer(kind: String, digest: Digest, size: Long)

/** What a registry says a model consists of.
  *
  * @param text         the manifest as it was received; this is what the store keeps
  * @param layers       its files, including the configuration, with each digest listed once
  * @param declarations every layer it lists, in order, before repeated digests are dropped
  */
final case class Manifest(text: String, layers: Seq[Layer], declarations: Seq[Layer]):
  val bytes: Long = Manifest.bytes(layers)

  /** The files that hold the text of a licence. */
  def licences: Seq[Layer] = layers.filter(_.kind == Manifest.Licence)

  /** The files that hold the model's weights: one in every model that can be run. */
  def weights: Seq[Layer] = layers.filter(_.kind == Manifest.Weights)

object Manifest:
  private[pull] def bytes(layers: Seq[Layer]): Long = layers.foldLeft(0L)((n, l) => Math.addExact(n, l.size))

  val Licence   = "application/vnd.ollama.image.license"
  val Weights   = "application/vnd.ollama.image.model"
  val Projector = "application/vnd.ollama.image.projector"
  val Draft     = "application/vnd.ollama.image.draft"
  val Template  = "application/vnd.ollama.image.template"
  val Settings  = "application/vnd.ollama.image.params"

  /** Parses the manifest in `text`. Returns none if `text` is not a manifest, or if the
    * manifest names a file by something that is not a digest.
    */
  def parse(text: String): Option[Manifest] =
    Try {
      val json   = ujson.read(text)
      val listed = json.obj.get("config").toSeq ++ json("layers").arr
      listed.map(entry => Digest.parse(entry("digest").str).map(Layer(entry("mediaType").str, _, entry("size").num.toLong)))
    }.filter(layers => layers.nonEmpty && layers.forall(_.exists(_.size >= 0)))
      .map { layers =>
        val declarations = layers.flatten
        Manifest(text, declarations.distinctBy(_.digest), declarations)
      }.toOption
