package scallama.pull

import java.nio.channels.FileChannel
import java.nio.file.{Path, StandardOpenOption}
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantLock
import scala.util.{Try, Using}

/** Serialises what a pull does to one blob, in this process and in any other that pulls into
  * the same store. The lock file is beside the partial file, so a store's own folder says
  * which blobs are being worked on. A thread takes its own gate first because overlapping
  * file-lock attempts in one JVM throw instead of waiting: without the gate a second thread
  * would fail rather than take its turn.
  */
private[pull] object BlobLock:
  // The gates belong to this object, added for a digest when it is first pulled and kept for
  // the process's life: a gate costs almost nothing, and removing one while another thread is
  // between looking it up and taking it would let two through.
  private val gates = ConcurrentHashMap[Path, ReentrantLock]()

  def holding[A](part: Path)(change: => A): A =
    val folder = Try(part.getParent.toRealPath()).getOrElse(part.getParent.toAbsolutePath.normalize)
    val key    = folder.resolve(part.getFileName)
    val gate   = gates.computeIfAbsent(key, _ => new ReentrantLock())
    gate.lock()
    try
      val lockFile = key.resolveSibling(key.getFileName.toString + ".lock")
      Using.resource(FileChannel.open(lockFile, StandardOpenOption.CREATE, StandardOpenOption.WRITE)) { channel =>
        Using.resource(channel.lock())(_ => change)
      }
    finally gate.unlock()
