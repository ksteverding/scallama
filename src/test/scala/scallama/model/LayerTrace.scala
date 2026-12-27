package scallama.model

import java.io.{BufferedInputStream, BufferedOutputStream, InputStream}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.US_ASCII
import java.nio.file.{Files, Path, StandardOpenOption}
import scala.annotation.tailrec
import scala.util.Using
import scallama.{loop, sumOf}

/** One vector at a time, in execution order. See docs/testing.md for the interchange format. */
object LayerTrace:
  final case class Point(position: Int, token: Int, layer: Int, visit: Int, block: String, state: String, stream: Int = 0):
    override def toString: String = s"position $position token $token layer $layer visit $visit $block $state stream $stream"

  final case class Record(at: Point, values: Array[Float])
  final case class Limits(absolute: Double = 1e-5, relative: Double = 1e-3):
    require(Seq(absolute, relative).forall(x => x.isFinite && x >= 0), "limits must be finite and nonnegative")
    def bound(scale: Double): Double = absolute + relative * scale

  private val Header = "scallama-layers 1"
  // Bound allocations even for a damaged length field. The largest records are recurrent matrices.
  private val MaxValues = 1 << 24

  def write(path: Path)(run: (Record => Unit) => Unit): Unit =
    val file = Files.newOutputStream(path, StandardOpenOption.CREATE_NEW)
    try Using.resource(BufferedOutputStream(file)) { out =>
      def line(text: String): Unit = out.write((text + "\n").getBytes(US_ASCII))
      line(Header)
      run { case Record(p, values) =>
        require(values.nonEmpty && values.length <= MaxValues, s"$p has ${values.length} values")
        line(s"${p.position} ${p.token} ${p.layer} ${p.visit} ${p.block} ${p.state} ${p.stream} ${values.length}")
        val data = ByteBuffer.allocate(4 * values.length).order(ByteOrder.LITTLE_ENDIAN)
        data.asFloatBuffer().put(values)
        out.write(data.array())
      }
      line("end")
    }
    catch case scala.util.control.NonFatal(error) =>
      try Files.deleteIfExists(path): Unit
      catch case scala.util.control.NonFatal(cleanup) => error.addSuppressed(cleanup)
      throw error

  private class Reader(path: Path, in: InputStream):
    private def line(): String =
      val text = new StringBuilder
      @tailrec def next(): String = in.read() match
        case 10 => text.result()
        case c =>
          require(c >= 32 && c < 127 && text.length < 256, s"$path has an invalid or incomplete record header")
          text.append(c.toChar)
          next()
      next()

    require(line() == Header, s"$path needs a '$Header' header")

    def read(): Option[Record] = line() match
      case "end" =>
        require(in.read() == -1, s"$path has data after end")
        None
      case header => header.split(" ", -1) match
        case Array(pos, token, layer, visit, block, state, stream, count) =>
          def number(s: String) = s.toIntOption.getOrElse(throw IllegalArgumentException(s"$path has an invalid record '$header'"))
          val at = Point(number(pos), number(token), number(layer), number(visit), block, state, number(stream))
          val n = number(count)
          require(at.position >= 0 && at.token >= 0 && at.stream >= 0 && block.nonEmpty && state.nonEmpty &&
            n > 0 && n <= MaxValues, s"$path has an invalid record '$header'")
          val data = new Array[Byte](4 * n)
          require(in.readNBytes(data, 0, data.length) == data.length, s"$path ends inside $at")
          val values = new Array[Float](n)
          ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(values)
          Some(Record(at, values))
        case _ => throw IllegalArgumentException(s"$path has an invalid record '$header'")

  /** Relative to the larger of the two scales so swapping runs cannot change the verdict. */
  private def difference(at: Point, a: Array[Float], b: Array[Float], limits: Limits): Option[String] =
    def error(i: Int) = Math.abs(a(i).toDouble - b(i))
    def scale(i: Int) = Math.max(Math.abs(a(i).toDouble), Math.abs(b(i).toDouble))
    def rms(term: Int => Double) = Math.sqrt(sumOf(a.length) { i => val x = term(i); x * x } / a.length)
    a.indices.find(i => !a(i).isFinite || !b(i).isFinite) match
      case Some(i) => Some(s"$at nonfinite at index $i (${a(i)} vs ${b(i)})")
      case None =>
        // A recurrent matrix may have millions of entries. Find both maxima without boxing them.
        var worst = 0
        var largest = 0.0
        loop(a.length) { i =>
          if error(i) > error(worst) then worst = i
          largest = Math.max(largest, scale(i))
        }
        val peak = error(worst)
        val bound = limits.bound(largest)
        val average = Option.when(at.state == "residual" || at.state == "logits") {
          val threshold = limits.bound(rms(i => a(i)).max(rms(i => b(i))))
          (rms(error), threshold)
        }
        Option.when(peak > bound || average.exists((distance, limit) => distance > limit)) {
          val extra = average.fold("")((distance, limit) => f", RMS $distance%.6g (limit $limit%.6g)")
          f"$at index $worst (${a(worst)}%.9g vs ${b(worst)}%.9g), max error $peak%.6g (limit $bound%.6g)$extra"
        }

  /** None only when both complete, nonempty traces agree. */
  def compare(left: Path, right: Path, limits: Limits = Limits()): Option[String] =
    def open(path: Path) = BufferedInputStream(Files.newInputStream(path))
    Using.resources(open(left), open(right)) { (a, b) =>
      val first = Reader(left, a)
      val second = Reader(right, b)
      @tailrec def next(number: Long): Option[String] = (first.read(), second.read()) match
        case (None, None) =>
          require(number > 0, "two empty traces")
          None
        case (Some(x), None) => Some(s"$right ended before ${x.at}")
        case (None, Some(y)) => Some(s"$left ended before ${y.at}")
        case (Some(x), Some(y)) if x.at != y.at => Some(s"expected ${x.at}, found ${y.at}")
        case (Some(x), Some(y)) if x.values.length != y.values.length =>
          Some(s"${x.at} has ${x.values.length} vs ${y.values.length} values")
        case (Some(x), Some(y)) => difference(x.at, x.values, y.values, limits) match
          case None => next(number + 1)
          case found => found
      next(0)
    }
