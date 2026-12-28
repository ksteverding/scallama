package scallama.gguf

import java.lang.foreign.MemorySegment
import java.nio.charset.StandardCharsets.ISO_8859_1
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}

/** Linux's procfs names the backing device and inode of the actual mapping. The inode change
  * time distinguishes in-place rewrites even when the modification time is restored. If the
  * pathname already refers to another file, or procfs is unavailable, persistent expert records
  * are skipped. On overlayfs the devices differ by design, and the inode alone names the file.
  */
private[gguf] object MappedIdentity:
  def apply(path: Path, segment: MemorySegment): Option[String] = Try {
    val attrs = Files.readAttributes(path, "unix:dev,ino,size,lastModifiedTime,ctime")
    val dev = attrs.get("dev").toString.toLong
    // The Linux device number, split into major and minor as /proc/self/maps prints it.
    val major = ((dev >>> 8) & 0xfffL) | ((dev >>> 32) & 0xfffff000L)
    val minor = (dev & 0xffL) | ((dev >>> 12) & 0xffffff00L)
    val start = java.lang.Long.toHexString(segment.address()) + "-"
    Using.resource(Files.lines(Path.of("/proc/self/maps"), ISO_8859_1)) { lines =>
      lines.iterator().asScala.find(_.startsWith(start)).flatMap { line =>
        val fields = line.split(" +", 6)
        val device = fields(3).split(":").map(java.lang.Long.parseLong(_, 16))
        val overlay = Try(Files.getFileStore(path).`type`() == "overlay").getOrElse(false)
        Option.when(sameFile(device.toSeq, Seq(major, minor), overlay) && fields(4) == java.lang.Long.toUnsignedString(attrs.get("ino").toString.toLong) &&
          segment.byteSize().toString == attrs.get("size").toString) {
          s"${fields(3)}:${fields(4)}:${segment.byteSize()}:${attrs.get("lastModifiedTime")}:${attrs.get("ctime")}"
        }
      }
    }
  }.toOption.flatten

  /** Whether the device of a mapping and the device a file says it is on belong to the same
    * file. On overlayfs, the file system of a Docker container, a file says it is on the overlay
    * while its mapping names the device underneath (61 against 103:03 on a rented RTX 3090's
    * host, kernel 6.5, 11 Dec 2026). The inode, checked as well, then says which file it is.
    */
  private[gguf] def sameFile(mapped: Seq[Long], said: Seq[Long], overlay: Boolean): Boolean =
    overlay || mapped == said
