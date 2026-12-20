package scallama

import java.nio.ByteBuffer
import java.nio.ByteOrder.LITTLE_ENDIAN
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** An Ollama store that a suite makes up: manifests, and files with a GGUF header and no weights. */
trait MadeUpStore extends munit.FunSuite:
  protected val store = FunFixture[Path](_ => Files.createTempDirectory("scallama-store"), dir => Using.resource(Files.walk(dir))(_.iterator.asScala.toList).reverse.foreach(Files.delete(_)))

  protected type Meta = String | Int | Boolean | Array[Boolean] | Seq[String]

  /** A GGUF file of metadata only. */
  protected def gguf(entries: (String, Meta)*): Array[Byte] = ggufWith(Nil, entries*)

  /** The same with tensors of these names in its table, which lead to no data. */
  protected def ggufWith(tensors: Seq[String], entries: (String, Meta)*): Array[Byte] =
    val buffer = ByteBuffer.allocate(1 << 16).order(LITTLE_ENDIAN)
    def string(text: String): Unit =
      val bytes = text.getBytes(UTF_8)
      buffer.putLong(bytes.length).put(bytes): Unit
    buffer.putInt(0x46554747).putInt(3).putLong(tensors.length).putLong(entries.length): Unit
    entries.foreach { (key, value) =>
      string(key)
      value match
        case text: String => buffer.putInt(8); string(text)
        case n: Int       => buffer.putInt(4).putInt(n)
        case b: Boolean   => buffer.putInt(7).put(if b then 1.toByte else 0.toByte)
        case bs: Array[Boolean] =>
          buffer.putInt(9).putInt(7).putLong(bs.length)
          bs.foreach(b => buffer.put(if b then 1.toByte else 0.toByte))
        case words: Seq[?] =>
          buffer.putInt(9).putInt(8).putLong(words.length)
          words.foreach(word => string(word.toString))
    }
    tensors.foreach { name =>
      string(name)
      buffer.putInt(2).putLong(4).putLong(8).putInt(0).putLong(0)
    }
    java.util.Arrays.copyOf(buffer.array, buffer.position)

  /** Puts a model into the store: its manifest, and a blob for every layer given. */
  protected def put(root: Path, manifest: String, layers: (String, Array[Byte])*): Unit =
    val listed = layers.zipWithIndex.map { case ((kind, bytes), i) =>
      val digest = f"sha256:${(manifest + i).hashCode & 0xffffffffL}%064x"
      val blob   = root.resolve("blobs").resolve(digest.replace(':', '-'))
      Files.createDirectories(blob.getParent)
      if bytes.nonEmpty then Files.write(blob, bytes): Unit
      // The size a manifest gives is the size of the file in the registry: made up here.
      ujson.Obj("mediaType" -> s"application/vnd.ollama.image.$kind", "digest" -> digest, "size" -> (i + 1) * 1500000000L.toDouble)
    }
    val file = root.resolve("manifests").resolve(manifest)
    Files.createDirectories(file.getParent)
    Files.writeString(file, ujson.write(ujson.Obj("schemaVersion" -> 2, "layers" -> listed))): Unit
