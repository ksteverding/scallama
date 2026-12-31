package scallama.audio

import scallama.backend.{Activation, Backend, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}
import java.util.Arrays

private[audio] object Stem:
  // Three stride-two convolutions reduce both the time and pitch dimensions.
  inline val Reduction = 2 * 2 * 2
  inline def rows(frames: Int): Int = (frames + (Reduction - 1)) / Reduction

/** The beginning of Liquid's audio encoders. Three convolutions with a stride of two over the
  * spectrogram make one row of eight frames. The first takes one input channel and produces
  * many output channels. The two after it process each channel separately, and each is
  * followed by a product across the channels of a cell. The channels of all pitches of a row
  * are then projected to the width of the layers.
  *
  * @param timeFirst  whether the first of a kernel's two axes is time
  * @param activation what follows the first convolution and each product
  * @param maxRows    the most rows made at once
  */
private[audio] final class Stem[B <: Backend & Singleton](val backend: B, file: GgufFile, timeFirst: Boolean, activation: Activation, bands: Int, maxRows: Int):
  // The bands are checked when a recording is prepared (`AudioInput.prepare`). A model loaded
  // for text does not use its audio part.
  private val weights  = WeightLoader[backend.type](backend, file)
  private val first    = Downsampling[backend.type](backend, file, "a.conv1d.0", timeFirst)
  private val halvings = Seq(2, 5).map(i => Downsampling[backend.type](backend, file, s"a.conv1d.$i", timeFirst, perChannel = true))
  private val channels = first.out
  private val mixings  = Seq(3, 6).map(i => (weights.matrix(s"a.conv1d.$i", IArray(channels, channels), Dequant.all(file.tensor(s"a.conv1d.$i.weight"))), weights.vector(s"a.conv1d.$i.bias")))

  /** Width of the rows that are made. */
  val width: Int = file.tensor("a.pre_encode.out.weight").rows

  // The projection expects the channels of a row one pitch at a time. The file stores them one
  // channel at a time: all pitches of one channel, then those of the next.
  import Stem.Reduction
  private val pitches = bands / Reduction
  private val enter =
    val stored = Dequant.all(file.tensor("a.pre_encode.out.weight"))
    val across = Math.multiplyExact(pitches, channels)
    weights.matrix("a.pre_encode.out", IArray(width, across), Array.tabulate(Math.multiplyExact(width, across))(i => stored(i / across * across + i % channels * pitches + i % across / channels)))
  private val enterBias = weights.vector("a.pre_encode.out.bias")

  // The spectrogram of a part and the grids made from it. Each grid has half the rows and half
  // the pitches of the one before.
  private def grid(rows: Int, pitch: Int, depth: Int) =
    backend.allocRows(Math.multiplyExact(rows, Math.addExact(maxRows, 1)), Math.multiplyExact(pitch, depth))
  private val heard   = grid(Reduction, bands, 1)
  private val halves  = grid(4, bands / 2, channels)
  private val fourths = grid(2, bands / 4, channels)
  private val mixed   = grid(2, bands / 4, channels)

  /** How many rows a spectrogram of `frames` frames makes. */
  def rows(frames: Int): Int = Stem.rows(frames)

  /** Writes rows `from until until` of the layers' input into `to`, from a spectrogram of
    * `frames` frames with `bands` values each. Each halving needs the row before the first row
    * it produces, when that row exists.
    */
  def apply(spectrogram: Array[Float], frames: Int, from: Int, until: Int, to: backend.Buf): Unit =
    def halved(n: Int) = (n + 1) / 2
    val (half, quarter) = (halved(frames), halved(halved(frames)))
    // The rows of each grid that are needed to produce the wanted rows.
    val ofFrames   = FrameRange(Math.max(0, Reduction * from - (Reduction - 1)), Math.min(frames, Reduction * until))
    val ofHalves   = FrameRange(Math.max(0, 4 * from - 3), Math.min(half, 4 * until))
    val ofFourths  = FrameRange(Math.max(0, 2 * from - 1), Math.min(quarter, 2 * until))
    def offset(made: Int, of: FrameRange) = 2 * made - 1 - of.start

    backend.write(heard, Arrays.copyOfRange(spectrogram, ofFrames.start * bands, ofFrames.end * bands), ofFrames.length * bands)
    first(heard, ofFrames.length, bands, offset(ofHalves.start, ofFrames), ofHalves.length, halves)
    backend.activate(halves, ofHalves.length * (bands / 2) * channels, activation)
    halvings(0)(halves, ofHalves.length, bands / 2, offset(ofFourths.start, ofHalves), ofFourths.length, fourths)
    mix(fourths, ofFourths.length * (bands / 4), 0)
    halvings(1)(mixed, ofFourths.length, bands / 4, offset(from, ofFourths), until - from, fourths)
    mix(fourths, (until - from) * pitches, 1)
    backend.matmul(mixed, until - from)(enter -> to)
    backend.addBias(to, enterBias, until - from, width)

  /** Multiplies the channels of `n` cells by matrix `which`, applies the activation and writes
    * the result into `mixed`.
    */
  private def mix(cells: backend.Buf, n: Int, which: Int): Unit =
    val (weight, shift) = mixings(which)
    backend.matmul(cells, n)(weight -> mixed)
    backend.addBias(mixed, shift, n, channels)
    backend.activate(mixed, n * channels, activation)

/** Rows `start until end` of a grid. */
private final case class FrameRange(start: Int, end: Int):
  def length: Int = end - start
