package scallama.model

import java.io.RandomAccessFile
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.Files
import scala.collection.mutable
import scala.util.Using
import scallama.median

/** The first engine saves one vector at a time. After it closes, the next engine can
  * read the same taps in a different pass order. Only its worker uses the scratch arrays.
  */
private[scallama] final class LensResiduals(config: ModelConfig, taps: IndexedSeq[LensTap], file: RandomAccessFile):
  import LensResiduals.*
  private val index = taps.iterator.zipWithIndex.toMap
  private val count = Residual.streams(config)
  private val buffer = ByteBuffer.allocate(Math.multiplyExact(config.dim, 4)).order(ByteOrder.LITTLE_ENDIAN)
  private val previous = new Array[Float](config.dim)
  private val saved = mutable.BitSet.empty
  private val distances = Array.fill(Math.multiplyExact(taps.length, count))(Double.NaN)
  private val aboveFloor = mutable.BitSet.empty
  private val tiny = mutable.BitSet.empty

  private def seek(tap: LensTap, stream: Int, values: Array[Float]): Int =
    require(values.length == config.dim && stream >= 0 && stream < count)
    if !values.forall(_.isFinite) then throw Nonfinite(tap, stream)
    val i = index(tap) * count + stream
    file.seek(i.toLong * buffer.capacity())
    i

  def save(tap: LensTap, stream: Int, values: Array[Float]): Unit =
    val i = seek(tap, stream, values)
    require(saved.add(i), s"repeated residual at $tap, stream $stream")
    buffer.asFloatBuffer().put(values)
    file.write(buffer.array())

  def compare(tap: LensTap, stream: Int, values: Array[Float]): Unit =
    val i = seek(tap, stream, values)
    require(saved.remove(i), s"unmatched residual at $tap, stream $stream")
    file.readFully(buffer.array())
    buffer.asFloatBuffer().get(previous)
    val distance = Residual.distance(previous, values)
    distances(i) = distance.relative
    if distance.rms <= Absolute then tiny.add(i): Unit
    else if distance.rms > Absolute + Relative * distance.scale then aboveFloor.add(i): Unit

  def result: Result =
    require(distances.forall(_.isFinite), "incomplete residual comparison")
    // Use the first observed layer to estimate ordinary differences, before an error in a
    // later layer can propagate. A lone layer has only the trace limits to go by.
    val width = taps.takeWhile(_.layer == taps.head.layer).length * count
    def effective(i: Int) = if tiny(i) then 0.0 else distances(i)
    val baseline = Option.when(width < distances.length)((0 until width).map(effective).median)
    val threshold = Relative.max(8 * baseline.getOrElse(0.0))
    // Taps are in layer order with the same positions in each layer.
    val changes = taps.indices.map { cell =>
      val streams = (0 until count).map { stream =>
        val i = cell * count + stream
        val step = effective(i) - (if i < width then 0.0 else effective(i - width))
        Change(taps(cell), stream, distances(i), step, aboveFloor(i) && step > threshold)
      }
      // Report the most distant stream that crossed the threshold, otherwise the most distant.
      streams.maxBy(c => (c.unusual, c.relative))
    }
    Result(changes.map(c => c.tap -> c).toMap, changes.find(_.unusual), baseline, threshold)

private[scallama] object LensResiduals:
  type Observe = (LensTap, Int, Array[Float]) => Unit
  final case class Change(tap: LensTap, stream: Int, relative: Double, step: Double, unusual: Boolean)
  final case class Result(cells: Map[LensTap, Change], first: Option[Change], baseline: Option[Double], threshold: Double)

  /** A state with a NaN or an infinity. Nothing after it can be compared. */
  final case class Nonfinite(tap: LensTap, stream: Int)
      extends IllegalArgumentException(s"nonfinite residual at layer ${tap.layer}, position ${tap.row}, stream $stream")

  // The lower limits of the layer trace. A near-zero row needs the absolute term too.
  private[scallama] val Absolute = 1e-5
  private[scallama] val Relative = 1e-3

  def withFile[A](work: RandomAccessFile => A): A =
    val path = Files.createTempFile("scallama-lens-", ".tmp")
    try Using.resource(RandomAccessFile(path.toFile, "rw")) { file =>
      // Unlink the file before reading the prompt. Closing it releases the space even on a failed run.
      Files.delete(path)
      work(file)
    }
    finally Files.deleteIfExists(path): Unit

  def comparing[A](config: ModelConfig, taps: IndexedSeq[LensTap])(work: LensResiduals => A): A =
    withFile(file => work(LensResiduals(config, taps, file)))
