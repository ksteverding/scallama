package scallama.pull

import java.nio.channels.FileChannel
import java.nio.file.{Path, StandardOpenOption}
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.locks.ReentrantLock
import scala.util.{Try, Using}

/** Serializes what a pull does to one blob, both in this process and in any other process
  * that pulls into the same store. The lock file is next to the partial file, so the store's
  * own folder shows which blobs are being worked on. A thread takes its own gate first,
  * because overlapping attempts to lock a file in one JVM throw an exception instead of
  * waiting. Without the gate, a second thread would fail instead of taking its turn.
  */
private[pull] object BlobLock:
  // The gates belong to this object. A gate is added for a digest when that digest is first
  // pulled, and kept for the life of the process. A gate costs almost nothing, and removing
  // one while another thread is between looking it up and taking it would let two threads
  // through.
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
