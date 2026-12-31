package scallama

import scallama.cuda.FileStore
import scallama.gguf.SplitParts
import java.nio.file.{Files, Path}
import scala.util.Try

/** The identity of a model's files, in part order. Names can change or refer to the same file. */
private[scallama] final case class ModelStamp(key: String, parts: Int)

private[scallama] object ModelStamp:
  private val Fields = Seq("dev", "ino", "size", "lastModifiedTime", "ctime")
  private val Attributes = Fields.mkString("unix:isRegularFile,", ",", "")

  /** The first file alone identifies the cache entry. Its saved part count lets us check
    * the whole model without reading a GGUF header again.
    */
  def read(path: Path, parts: Int = 1): Option[ModelStamp] = Try {
    require(parts >= 1 && parts <= 99999) // SplitParts uses five digits for the count.
    val files =
      if parts == 1 then Iterator.single(path)
      else
        val name = Option(path.getFileName).fold("")(_.toString)
        val first = SplitParts.ending(1, parts)
        require(name.endsWith(first))
        val prefix = name.stripSuffix(first)
        (1 to parts).iterator.map(no => path.resolveSibling(prefix + SplitParts.ending(no, parts)))
    ModelStamp(FileStore.key(files.map(identityOf).toVector*), parts)
  }.toOption

  // The inode changes on replacement. Its change time catches a rewrite with the old modification time.
  private def identityOf(file: Path): String =
    val attributes = Files.readAttributes(file, Attributes)
    require(attributes.get("isRegularFile") == java.lang.Boolean.TRUE && Files.isReadable(file))
    Fields.map(key => attributes.get(key).toString).mkString(":")
