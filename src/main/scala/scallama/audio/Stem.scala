package scallama.audio

import scallama.backend.{Activation, Backend, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}

private[audio] object Stem:
  // Three stride-two convolutions reduce both the time and pitch dimensions.
  inline val Reduction = 2 * 2 * 2
  inline def rows(frames: Int): Int = (frames + (Reduction - 1)) / Reduction

/** The beginning of Liquid's audio encoders: three convolutions in steps of two over the
  * spectrogram make one row of eight frames. The first has many channels out of one; the two
  * after it take every channel on its own and are each followed by a product over the
  * channels of a cell. The channels of all pitches of a row are then projected to the width
  * of the layers.
  *
  * @param timeFirst  whether the first of a kernel's two axes is time
  * @param activation what follows the first convolution and each product
  * @param maxRows    most rows made in one go
  */
private[audio] final class Stem[B <: Backend & Singleton](val backend: B, file: GgufFile, timeFirst: Boolean, activation: Activation, bands: Int, maxRows: Int):
  // The bands are checked when a recording is prepared (`AudioInput.prepare`): a model loaded
  // for text does not use its audio part.
  private val weights  = WeightLoader[backend.type](backend, file)
  private val first    = Downsampling[backend.type](backend, file, "a.conv1d.0", timeFirst)
  private val halvings = Seq(2, 5).map(i => Downsampling[backend.type](backend, file, s"a.conv1d.$i", timeFirst, perChannel = true))
  private val channels = first.out
  private val mixings  = Seq(3, 6).map(i => (weights.matrix(s"a.conv1d.$i", IArray(channels, channels), Dequant.all(file.tensor(s"a.conv1d.$i.weight"))), weights.vector(s"a.conv1d.$i.bias")))

  /** Width of the rows that are made. */
  val width: Int = file.tensor("a.pre_encode.out.weight").rows

  // The projection takes the channels of a row pitch by pitch; the file has it for the
  // pitches channel by channel.
  import Stem.Reduction
  private val pitches = bands / Reduction
  private val enter =
    val stored = Dequant.all(file.tensor("a.pre_encode.out.weight"))
    val across = Math.multiplyExact(pitches, channels)
    weights.matrix("a.pre_encode.out", IArray(width, across), Array.tabulate(Math.multiplyExact(width, across))(i => stored(i / across * across + i % channels * pitches + i % across / channels)))
  private val enterBias = weights.vector("a.pre_encode.out.bias")

  // The spectrogram of a part, and the grids made of it: each has half the rows and half the
  // pitches of the one before.
  private def grid(rows: Int, pitch: Int, depth: Int) =
    backend.allocRows(Math.multiplyExact(rows, Math.addExact(maxRows, 1)), Math.multiplyExact(pitch, depth))
  private val heard   = grid(Reduction, bands, 1)
  private val halves  = grid(4, bands / 2, channels)
  private val fourths = grid(2, bands / 4, channels)
  private val mixed   = grid(2, bands / 4, channels)

  /** How many rows a spectrogram of `frames` frames makes. */
  def rows(frames: Int): Int = Stem.rows(frames)

  /** Rows `from until until` of what the layers begin with, into `to`, from a spectrogram of
    * `frames` frames of `bands` values. Every halving needs the row before the first one it
    * makes, where there is one.
    */
  def apply(spectrogram: Array[Float], frames: Int, from: Int, until: Int, to: backend.Buf): Unit =
    def halved(n: Int) = (n + 1) / 2
    val (half, quarter) = (halved(frames), halved(halved(frames)))
    // The rows of each grid that the rows wanted are made of.
    val ofFrames   = Stretch(Math.max(0, Reduction * from - (Reduction - 1)), Math.min(frames, Reduction * until))
    val ofHalves   = Stretch(Math.max(0, 4 * from - 3), Math.min(half, 4 * until))
    val ofFourths  = Stretch(Math.max(0, 2 * from - 1), Math.min(quarter, 2 * until))
    def offset(made: Int, of: Stretch) = 2 * made - 1 - of.start

    backend.write(heard, java.util.Arrays.copyOfRange(spectrogram, ofFrames.start * bands, ofFrames.end * bands), ofFrames.length * bands)
    first(heard, ofFrames.length, bands, offset(ofHalves.start, ofFrames), ofHalves.length, halves)
    backend.activate(halves, ofHalves.length * (bands / 2) * channels, activation)
    halvings(0)(halves, ofHalves.length, bands / 2, offset(ofFourths.start, ofHalves), ofFourths.length, fourths)
    mix(fourths, ofFourths.length * (bands / 4), 0)
    halvings(1)(mixed, ofFourths.length, bands / 4, offset(from, ofFourths), until - from, fourths)
    mix(fourths, (until - from) * pitches, 1)
    backend.matmul(mixed, until - from)(enter -> to)
    backend.addBias(to, enterBias, until - from, width)

  /** The channels of `n` cells mixed by product `which`, then the activation, into `mixed`. */
  private def mix(cells: backend.Buf, n: Int, which: Int): Unit =
    val (weight, shift) = mixings(which)
    backend.matmul(cells, n)(weight -> mixed)
    backend.addBias(mixed, shift, n, channels)
    backend.activate(mixed, n * channels, activation)

/** Rows `start until end` of a grid. */
private final case class Stretch(start: Int, end: Int):
  def length: Int = end - start
