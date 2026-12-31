package scallama.audio

import scallama.backend.{Backend, Loudness, WeightLoader}
import java.util.Arrays

/** How pitch is laid out along the bands of a spectrogram. */
enum MelScale:
  /** Linear below 1,000 Hz and logarithmic above; each band is normalized to the same area. */
  case Slaney

  /** Logarithmic throughout (the scale of the HTK toolkit), every band peaking at one. */
  case Htk

  /** The position of `hz` on the scale. */
  def of(hz: Double): Double = this match
    case Htk    => MelScale.HtkMels * Math.log10(1.0 + hz / MelScale.HtkHz)
    case Slaney => if hz < MelScale.Knee then hz * MelScale.Slope else MelScale.Knee * MelScale.Slope + Math.log(hz / MelScale.Knee) / MelScale.Step

  /** The frequency at `mel` on the scale. */
  def hz(mel: Double): Double = this match
    case Htk    => MelScale.HtkHz * (Math.pow(10.0, mel / MelScale.HtkMels) - 1.0)
    case Slaney => if mel < MelScale.Knee * MelScale.Slope then mel / MelScale.Slope else MelScale.Knee * Math.exp((mel - MelScale.Knee * MelScale.Slope) * MelScale.Step)

object MelScale:
  /** The frequency offset and the number of mels per decade used by both conversions of the HTK scale. */
  private inline val HtkHz   = 700.0
  private inline val HtkMels = 2595.0

  private val Knee  = 1000.0
  private val Slope = 3.0 / 200.0
  private val Step  = Math.log(6.4) / 27.0

/** A spectrogram on a mel scale. Sound is cut into overlapping frames, each multiplied by a
  * window, transformed into frequencies, and summed into `bands` overlapping triangular bands.
  * This class describes it; a backend computes it (`Backend.spectrogram`, through `on`), as
  * llama.cpp computes it for the encoders that read it (MIT License; see NOTICE).
  *
  * @param size     samples in a frame, which is also the length of the transform
  * @param hop      samples from one frame to the next
  * @param window   the weights of the samples of a frame, `size` of them
  * @param bands    number of bands per frame
  * @param rate     samples per second
  * @param scale    how the bands are laid out between 0 Hz and half the rate
  * @param loudness what a band's energy is turned into
  */
final class Spectrogram(val size: Int, val hop: Int, val window: Array[Float], val bands: Int, rate: Int, scale: MelScale, val loudness: Loudness):
  require(window.length == size, "the window covers a frame")
  val bins: Int = size / 2 + 1

  /** Per band the weight of every frequency: a triangle between the band's neighbours. */
  val filters: Array[Float] =
    import Spectrogram.MinSpan
    val count       = Math.multiplyExact(bands, bins)
    val (low, high) = (scale.of(0.0), scale.of(rate / 2.0))
    val edges       = Array.tabulate(Math.addExact(bands, 2))(i => scale.hz(low + (high - low) * i / (bands + 1)))
    Array.tabulate(count) { i =>
      val (band, hz)            = (i / bins, (i % bins) * rate.toDouble / size)
      val (left, centre, right) = (edges(band), edges(band + 1), edges(band + 2))
      val rise                  = if hz >= left && hz <= centre then (hz - left) / Math.max(MinSpan, centre - left) else 0.0
      val fall                  = if hz > centre && hz <= right then (right - hz) / Math.max(MinSpan, right - centre) else 0.0
      val area                  = if scale == MelScale.Slaney then 2.0 / Math.max(MinSpan, right - left) else 1.0
      ((rise + fall) * area).toFloat
    }

  /** How many whole frames `samples` samples hold. */
  def frames(samples: Int): Int = if samples < size then 0 else (samples - size) / hop + 1

  /** This spectrogram as `backend` makes it. */
  def on(backend: Backend): Spectrogram.OnBackend = Spectrogram.OnBackend(this, backend)

object Spectrogram:
  /** All three encoders advance by 10 ms at `AudioInput.SampleRate`. D1 Omni and LFM3 take
    * 25 ms of sound per frame. D1 Omni and Gemma 4 pad the frame to a power of two for the
    * transform.
    */
  private[audio] inline val Hop             = 160
  private[audio] inline val Frame25ms       = 400
  private[audio] inline val PaddedTransform = 512

  /** Keep the divisor positive when two band edges coincide. The floor is chosen, not measured. */
  private inline val MinSpan = 1e-30

  /** Frames made in one go: half a minute of them at ten milliseconds each. */
  private val AtATime = 3000

  /** A spectrogram on a backend, which computes a segment of frames at a time. */
  final class OnBackend(of: Spectrogram, backend: Backend):
    import of.{bands, hop, size}
    private val window  = WeightLoader.matrix(backend)("window", IArray(size), of.window)
    private val filters = WeightLoader.matrix(backend)("bands", IArray(bands, of.bins), of.filters)
    private val sound   = backend.alloc(Math.addExact(Math.multiplyExact(AtATime - 1, hop), size))
    private val made    = backend.allocRows(AtATime, bands)

    /** The first `count` frames of `samples`, `bands` values each, frame after frame. */
    def apply(samples: Array[Float], count: Int): Array[Float] =
      require(count <= of.frames(samples.length), "the samples hold fewer frames")
      (0 until count by AtATime).toArray.flatMap { from =>
        val n      = Math.min(AtATime, count - from)
        val length = (n - 1) * hop + size
        backend.write(sound, Arrays.copyOfRange(samples, from * hop, from * hop + length), length)
        backend.spectrogram(sound, n, hop, size, window, filters, bands, of.loudness, made)
        backend.readArray(made, 0, n * bands)
      }

  /** A Hann window of `length` samples centred in a frame of `size`, with zeros on both sides.
    * The window starts and ends at zero.
    */
  def hannCentred(length: Int, size: Int): Array[Float] =
    val before = (size - length) / 2
    Array.tabulate(size)(i => if i >= before && i < before + length then (0.5 - 0.5 * Math.cos(2.0 * Math.PI * (i - before) / (length - 1))).toFloat else 0f)

  /** A Hann window of `length` samples followed by zeros up to `size`. It is periodic: a second
    * period would start right after it.
    */
  def hann(length: Int, size: Int): Array[Float] =
    Array.tabulate(size)(i => if i < length then (0.5 - 0.5 * Math.cos(2.0 * Math.PI * i / length)).toFloat else 0f)
