package scallama.cuda

import scallama.backend.StartProgress
import java.nio.channels.FileChannel
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path, Paths, StandardCopyOption, StandardOpenOption}
import java.security.MessageDigest
import scala.collection.mutable
import scala.util.{Try, Using}

/** What scallama keeps on disk between runs, so that starting costs less the second time: the
  * kernels as they were compiled, and what was measured on a device. All of it can be deleted
  * at any time and is made again.
  *
  * @param dir       the directory, or none: then nothing is kept
  * @param preparing receives reports of what is made to be kept while a start makes it
  */
private[scallama] final class FileStore(dir: Option[Path], val preparing: StartProgress = StartProgress.Silent):
  /** The same directory, with what is made reported to `to`. */
  def reporting(to: StartProgress): FileStore = FileStore(dir, to)

  /** The text kept under `name` in the folder for `kind`, if there is one. */
  def text(kind: String, name: String): Option[String] =
    dir.flatMap(at => Try(Files.readString(at.resolve(kind).resolve(name))).toOption)

  /** A small record. A damaged file cannot make a lookup allocate its whole length. */
  def boundedText(kind: String, name: String, limit: Int): Option[String] = dir.flatMap { at =>
    val file = at.resolve(kind).resolve(name)
    Try {
      require(Files.isRegularFile(file))
      val bytes = Using.resource(Files.newInputStream(file))(_.readNBytes(limit + 1))
      require(bytes.length <= limit)
      String(bytes, UTF_8)
    }.toOption
  }

  /** The bytes kept under `name` in the folder for `kind`, if there are any. */
  def bytes(kind: String, name: String): Option[Array[Byte]] =
    dir.flatMap(at => Try(Files.readAllBytes(at.resolve(kind).resolve(name))).toOption)

  /** Limits the read to the expected layout, even if the named file is replaced. */
  def sizedBytes(kind: String, name: String, size: Int): Option[Array[Byte]] = dir.flatMap { at =>
    val file = at.resolve(kind).resolve(name)
    Try(Option.when(Files.isRegularFile(file) && Files.size(file) == size) {
      scala.util.Using.resource(Files.newInputStream(file))(_.readNBytes(size + 1))
    }).toOption.flatten.filter(_.length == size)
  }

  /** Keeps `text` under `name`. It is written to a file next to it and then moved into place,
    * so a reader never finds half of it. Failure to write is not an error.
    */
  def keep(kind: String, name: String, text: String): Unit = keep(kind, name, text.getBytes(UTF_8))

  /** Keeps `bytes` under `name`, as a text is kept. */
  def keep(kind: String, name: String, bytes: Array[Byte]): Unit =
    for at <- dir do
      Try {
        val folder = Files.createDirectories(at.resolve(kind))
        val beside = Files.createTempFile(folder, name, ".part")
        try
          Files.write(beside, bytes)
          Files.move(beside, folder.resolve(name), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        finally Files.deleteIfExists(beside): Unit
      }.fold(_ => (), _ => ())

  /** The lock file stays in place when the data file is atomically replaced. Local writers
    * are serialized too, since overlapping JVM file locks fail instead of waiting.
    */
  def merge(kind: String, name: String, limit: Int = Int.MaxValue)(update: Option[String] => String): Unit = for at <- dir do
    FileStore.synchronized {
      Try {
        val folder = Files.createDirectories(at.resolve(kind))
        val lock = folder.resolve(name + ".lock")
        Using.resource(FileChannel.open(lock, StandardOpenOption.CREATE, StandardOpenOption.WRITE)) { channel =>
          Using.resource(channel.lock()) { _ =>
            val file = folder.resolve(name)
            val current = if limit < Int.MaxValue then boundedText(kind, name, limit) else Option.unless(Files.notExists(file))(Files.readString(file))
            keep(kind, name, update(current))
          }
        }
      }: Unit
    }

private[scallama] object FileStore:
  /** Where things are kept unless a backend is told otherwise. This is the directory that
    * `SCALLAMA_CACHE_DIR` names, or nowhere if it is empty. Otherwise it is `scallama` in
    * the user's directory for caches.
    */
  def byDefault: FileStore = FileStore(
    sys.env.get("SCALLAMA_CACHE_DIR") match
      case Some("")   => None
      case Some(path) => Some(Paths.get(path))
      case None =>
        val caches = sys.env.get("XDG_CACHE_HOME").filter(_.nonEmpty).fold(Paths.get(sys.props("user.home"), ".cache"))(Paths.get(_))
        Some(caches.resolve("scallama")),
  )

  /** A name for what these texts decide together. */
  def key(parts: String*): String =
    val digest = MessageDigest.getInstance("SHA-256")
    for part <- parts do
      digest.update(part.getBytes(UTF_8))
      digest.update(0.toByte)
    digest.digest().take(16).map(byte => f"$byte%02x").mkString

/** What was measured on one device with one set of kernels, kept between runs: a line of
  * text for each measurement, which names what was measured and then gives the result.
  *
  * @param device everything the measurements depend on, in addition to what each of them names
  */
private final class MeasureStore(kept: FileStore, device: String, val persist: Boolean = true):
  private val name  = FileStore.key(device)
  private def records(text: Option[String]) = mutable.LinkedHashMap.from(
    text.toSeq.flatMap(_.linesIterator).flatMap { line =>
      line.split('\t') match
        case Array(what, value) => Some(what -> value)
        case _                  => None
    },
  )

  private val lasting = persist && Trials.dealt.get.isEmpty
  private val known   = records(if Trials.dealt.get.isEmpty then kept.text("measured", name) else None)

  // (Synchronized: the store of a card with a model is written on two threads: by the watcher
  // of its power limit and by the comparison of its choices while serving.)
  def apply(what: String): Option[String] = synchronized(known.get(what))

  def update(what: String, value: String): Unit = updateAll(Seq(what -> value))

  def updateAll(entries: Seq[(String, String)]): Unit = synchronized {
    known ++= entries
    kept.preparing.advanced(StartProgress.Step.Trials, 1)
    if lasting then kept.merge("measured", name) { current =>
      val merged = records(current)
      // Keep local measurements from an earlier failed write. Disk wins for every
      // key published before, except the entries this writer is changing now.
      known.foreach((key, value) => merged.getOrElseUpdate(key, value): Unit)
      merged ++= entries
      known.clear()
      known ++= merged
      merged.iterator.map((what, value) => s"$what\t$value\n").mkString
    }
  }
