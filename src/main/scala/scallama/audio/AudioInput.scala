package scallama.audio

import scallama.{Lru, MediaLimits, Preparation}
import scallama.backend.{Backend, WeightLoader}
import scallama.gguf.{Dequant, GgufFile, TensorInfo}
import scallama.video.Ffmpeg

/** Sound made ready for an encoder: one channel at the model's rate, the number of input rows
  * of the language model it becomes, and a digest of the file it came from.
  */
final case class PreparedAudio(samples: Array[Float], rows: Int, digest: String)

/** How a model family takes sound: what can be decided without a device. */
trait AudioInput:
  /** Samples per second the model listens at. */
  def rate: Int

  /** How many input rows of the language model a recording of `samples` samples becomes. */
  def rows(samples: Int): Int

  /** Samples of sound that a row stands for. */
  def rowSamples: Int

  /** The fewest samples that make a row. */
  def shortest: Int = 1

  /** How many samples the model hears from the beginning, if it takes only a prefix. */
  def longest: Option[Int] = None

  def encoder(backend: Backend): SoundEncoder

  /** Why this input cannot hear what its file describes, where the shape of the encoder's
    * spectrogram is one its stem cannot read. Asked when a recording is prepared, not when the
    * model is loaded: a model loaded for text does not use its audio part.
    */
  def refusal: Option[String] = None

  /** Decodes a sound file and brings it to the model's rate, or says why it cannot be used.
    * WAV files are read here; anything else is left to the program ffmpeg, if it is there.
    */
  def prepare(encoded: Array[Byte], budget: Long = MediaLimits.AudioSamples): Either[String, PreparedAudio] =
    refusal.fold(read(encoded, budget))(Left(_))

  private def read(encoded: Array[Byte], budget: Long): Either[String, PreparedAudio] =
    val maximum = Preparation.soundLimit(budget)
    val samples: Either[String, Array[Float]] = Waveform.decode(encoded, rate, maximum, longest) match
      case Right(decoded) => Right(decoded)
      // A WAV over the limit is still a WAV: ffmpeg would decode the same too much sound.
      case Left(Waveform.Problem.TooLong(message)) => Left(message)
      case Left(Waveform.Problem.Invalid(_)) =>
        Ffmpeg.withFile(encoded)(Ffmpeg.sound(_, rate, None, maximum, longest)).left.map(failure => s"not a WAV file, and ${failure.message}")
    samples.filterOrElse(_.length >= shortest, "the audio is empty or too short to be heard").map(samples => PreparedAudio(samples, rows(samples.length), scallama.digest(encoded)))

/** Turns prepared sound into input rows of the language model, on a device. */
trait SoundEncoder:
  /** The input rows `first until first + count` of a recording, row after row. */
  def encode(audio: PreparedAudio, first: Int, count: Int): Array[Float]

/** An encoder that has to hear a recording as a whole before it can give any of its rows. It
  * keeps the rows of the recordings heard last, since a long one is asked for in parts.
  *
  * @param dim width of a row
  */
abstract class WholeSoundEncoder(dim: Int) extends SoundEncoder:
  private val heard = Lru[String, Array[Float]](WholeSoundEncoder.Kept)

  /** All rows of a recording. */
  protected def all(samples: Array[Float]): Array[Float]

  final def encode(audio: PreparedAudio, first: Int, count: Int): Array[Float] =
    val rows = heard.getOrElseUpdate(audio.digest)(all(audio.samples))
    java.util.Arrays.copyOfRange(rows, first * dim, (first + count) * dim)

object WholeSoundEncoder:
  private val Kept = 2

object AudioInput:
  /** Samples per second of the mono sound the input encoders hear after resampling. */
  private[audio] inline val SampleRate = 16000

  /** The kinds of sound encoder this engine runs, as a file names them. */
  val Kinds: Set[String] = Set(Gemma4Waveform.Kind, Gemma4Audio.Kind, Lfm3Audio.Kind, D1OmniAudio.Kind)

  /** Why mel bands cannot be heard: the stem's three halvings need a grid whose pitch count is
    * a positive multiple of eight. Asked when a recording is prepared (`prepare`), so a model
    * loaded for text is not refused for its audio part.
    */
  private[audio] def stemRefusal(bands: Int): Option[String] =
    Option.unless(bands > 0 && bands % Stem.Reduction == 0)(s"clip.audio.num_mel_bins is $bands, where the audio encoder's three halvings need a positive multiple of ${Stem.Reduction}")

  /** The sound input a file describes, if it is one this engine implements. */
  def open(file: GgufFile): Option[AudioInput] = file.get[String]("clip.audio.projector_type").collect {
    case Gemma4Waveform.Kind => Gemma4Waveform(file)
    case Gemma4Audio.Kind    => Gemma4Audio(file)
    case Lfm3Audio.Kind      => Lfm3Audio(file)
    case D1OmniAudio.Kind    => D1OmniAudio(file)
  }

/** A convolution of three by three in steps of two over a spectrogram, as the encoders begin
  * with (see `Backend.halvingConv`): a grid of `time × pitch` cells becomes one of half the
  * size each way, rounded up, with other channels.
  *
  * @param name       what the file calls it; its bias, if it has one, is added
  * @param timeFirst  whether the first of a stored kernel's two axes is time (and the second pitch)
  * @param perChannel whether every channel is convolved on its own
  */
private[scallama] final class Downsampling[B <: Backend & Singleton](val backend: B, file: GgufFile, name: String, timeFirst: Boolean, perChannel: Boolean = false):
  private val kernel: TensorInfo = file.tensor(s"$name.weight")
  private val Seq(made, from)    = kernel.shape.take(2).toSeq

  /** Channels of the result, and of the grid it is made from. */
  val out: Int = made
  val in: Int  = if perChannel then made else from

  private val weights = WeightLoader[backend.type](backend, file)
  // Stored: per channel out and channel in, three by three weights. Kept: per channel out
  // and place in the square, time by time, a weight per channel in.
  private val taps =
    val values = Dequant.all(kernel)
    weights.matrix(name, IArray(out, 9 * from), Array.tabulate(out * 9 * from) { i =>
      val (o, tap, c) = (i / (9 * from), i / from % 9, i % from)
      values((o * from + c) * 9 + (if timeFirst then tap else tap % 3 * 3 + tap / 3))
    })
  private val bias = file.tensorOpt(s"$name.bias").map(t => weights.vector(Dequant.all(t)))

  /** `count` rows in time of the result into `y`, from a grid of `rows × pitch` cells in `x`.
    * The first of them is centred on row `offset + 1` of `x`: on the first row of a grid that
    * `x` holds from its beginning when `offset` is -1.
    */
  def apply(x: backend.Buf, rows: Int, pitch: Int, offset: Int, count: Int, y: backend.Buf): Unit =
    backend.halvingConv(x, rows, pitch, in, taps, out, perChannel, offset, count, y)
    bias.foreach(backend.addBias(y, _, count * ((pitch + 1) / 2), out))
