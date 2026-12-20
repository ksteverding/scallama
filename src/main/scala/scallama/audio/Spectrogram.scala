package scallama.audio

import scallama.backend.{Backend, Loudness, WeightLoader}

/** How pitch is laid out along the bands of a spectrogram. */
enum MelScale:
  /** Linear below 1,000 Hz and logarithmic above, each band weighed to the same area. */
  case Slaney

  /** Logarithmic throughout (the scale of the HTK toolkit), every band peaking at one. */
  case Htk

  /** The place of `hz` on the scale. */
  def of(hz: Double): Double = this match
    case Htk    => 2595.0 * Math.log10(1.0 + hz / 700.0)
    case Slaney => if hz < MelScale.Knee then hz * MelScale.Slope else MelScale.Knee * MelScale.Slope + Math.log(hz / MelScale.Knee) / MelScale.Step

  /** The frequency at `mel` on the scale. */
  def hz(mel: Double): Double = this match
    case Htk    => 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0)
    case Slaney => if mel < MelScale.Knee * MelScale.Slope then mel / MelScale.Slope else MelScale.Knee * Math.exp((mel - MelScale.Knee * MelScale.Slope) * MelScale.Step)

object MelScale:
  private val Knee  = 1000.0
  private val Slope = 3.0 / 200.0
  private val Step  = Math.log(6.4) / 27.0

/** A spectrogram on a mel scale: sound cut into overlapping frames, each weighed by a window,
  * taken apart into frequencies and summed up in `bands` overlapping triangular bands. This
  * class says which; a backend computes it (`Backend.spectrogram`, by way of `on`), as
  * llama.cpp computes it for the encoders that read it (MIT License; see NOTICE).
  *
  * @param size     samples of a frame, which is also the length of the transform
  * @param hop      samples from one frame to the next
  * @param window   the weights of the samples of a frame, `size` of them
  * @param bands    bands per frame
  * @param rate     samples per second
  * @param scale    how the bands are laid out between 0 Hz and half the rate
  * @param loudness what a band's energy is turned into
  */
final class Spectrogram(val size: Int, val hop: Int, val window: Array[Float], val bands: Int, rate: Int, scale: MelScale, val loudness: Loudness):
  require(window.length == size, "the window covers a frame")
  val bins: Int = size / 2 + 1

  /** Per band the weight of every frequency: a triangle between the band's neighbours. */
  val filters: Array[Float] =
    val (low, high) = (scale.of(0.0), scale.of(rate / 2.0))
    val edges       = Array.tabulate(bands + 2)(i => scale.hz(low + (high - low) * i / (bands + 1)))
    Array.tabulate(bands * bins) { i =>
      val (band, hz)            = (i / bins, (i % bins) * rate.toDouble / size)
      val (left, centre, right) = (edges(band), edges(band + 1), edges(band + 2))
      val rise                  = if hz >= left && hz <= centre then (hz - left) / Math.max(1e-30, centre - left) else 0.0
      val fall                  = if hz > centre && hz <= right then (right - hz) / Math.max(1e-30, right - centre) else 0.0
      val area                  = if scale == MelScale.Slaney then 2.0 / Math.max(1e-30, right - left) else 1.0
      ((rise + fall) * area).toFloat
    }

  /** How many whole frames `samples` samples hold. */
  def frames(samples: Int): Int = if samples < size then 0 else (samples - size) / hop + 1

  /** This spectrogram as `backend` makes it. */
  def on(backend: Backend): Spectrogram.On = Spectrogram.On(this, backend)

object Spectrogram:
  /** Frames made in one go: half a minute of them at ten milliseconds each. */
  private val AtATime = 3000

  /** A spectrogram on a backend, which makes a stretch of frames at a time. */
  final class On(of: Spectrogram, backend: Backend):
    import of.{bands, hop, size}
    private val window  = WeightLoader.matrix(backend)("window", IArray(size), of.window)
    private val filters = WeightLoader.matrix(backend)("bands", IArray(bands, of.bins), of.filters)
    private val sound   = backend.alloc((AtATime - 1) * hop + size)
    private val made    = backend.alloc(AtATime * bands)

    /** The first `count` frames of `samples`, `bands` values each, frame after frame. */
    def apply(samples: Array[Float], count: Int): Array[Float] =
      require(count <= of.frames(samples.length), "the samples hold fewer frames")
      (0 until count by AtATime).toArray.flatMap { from =>
        val n      = Math.min(AtATime, count - from)
        val length = (n - 1) * hop + size
        backend.write(sound, java.util.Arrays.copyOfRange(samples, from * hop, from * hop + length), length)
        backend.spectrogram(sound, n, hop, size, window, filters, bands, of.loudness, made)
        val heard = new Array[Float](n * bands)
        backend.read(made, 0, heard)
        heard
      }

  /** A Hann window of `length` samples that ends as it begins, at zero, in the middle of a
    * frame of `size`.
    */
  def hannCentred(length: Int, size: Int): Array[Float] =
    val before = (size - length) / 2
    Array.tabulate(size)(i => if i >= before && i < before + length then (0.5 - 0.5 * Math.cos(2.0 * Math.PI * (i - before) / (length - 1))).toFloat else 0f)

  /** A Hann window of `length` samples whose next period would begin right after it, followed
    * by zeros up to `size`.
    */
  def hann(length: Int, size: Int): Array[Float] =
    Array.tabulate(size)(i => if i < length then (0.5 - 0.5 * Math.cos(2.0 * Math.PI * i / length)).toFloat else 0f)
