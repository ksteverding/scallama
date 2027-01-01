package scallama.audio

import scallama.Sizes
import scallama.backend.{Backend, WeightLoader}
import scallama.gguf.{GgufFile, TensorInfo}
import java.util.Arrays

/** The audio input of the larger Gemma 4 ("unified audio"). The waveform at 16,000 samples per
  * second is cut into frames of 40 ms. Each frame is normalized and projected, and becomes
  * one input row of the language model. There is no audio encoder: the language model listens
  * to the samples.
  */
final class Gemma4Waveform(val file: GgufFile) extends AudioInput:
  require(file.get[String]("clip.audio.projector_type").contains(Gemma4Waveform.Kind), "not Gemma 4's input of sound in frames")

  val projection: TensorInfo = file.tensor("mm.a.input_projection.weight")
  val frame: Int             = projection.cols
  val dim: Int               = projection.rows
  val rate: Int              = AudioInput.SampleRate
  def rowSamples: Int        = frame

  /** One input row per frame; the last frame is filled up with silence. */
  def rows(samples: Int): Int = (samples + frame - 1) / frame

  def encoder(backend: Backend): SoundEncoder = Gemma4WaveformEncoder(this, backend)

object Gemma4Waveform:
  val Kind = "gemma4ua"

/** Turns prepared audio into input rows of the language model, on `backend`. */
final class Gemma4WaveformEncoder(val model: Gemma4Waveform, val backend: Backend) extends SoundEncoder:
  import model.{dim, frame}

  private val weights  = WeightLoader[backend.type](backend, model.file)
  private val project  = weights.float32(model.projection.name)
  private val unitGain = weights.ones(frame)
  private val frames   = backend.alloc(Sizes.elements(Gemma4WaveformEncoder.Batch, frame))
  private val rows     = backend.alloc(Sizes.elements(Gemma4WaveformEncoder.Batch, dim))

  /** Returns the input rows of frames `first until first + count`, with `dim` values each.
    * Every frame is normalized to a root mean square of one and then projected.
    */
  def encode(audio: PreparedAudio, first: Int, count: Int): Array[Float] =
    (0 until count by Gemma4WaveformEncoder.Batch).toArray.flatMap { start =>
      val n       = Math.min(Gemma4WaveformEncoder.Batch, count - start)
      val from    = (first + start) * frame
      // The last frame of a recording is filled up with silence.
      val samples = Arrays.copyOfRange(audio.samples, from, from + n * frame)
      backend.write(frames, samples, n * frame)
      backend.rmsNorm(frames, unitGain, n, frame, Gemma4WaveformEncoder.NormEps, frames)
      backend.matmul(frames, n)(project -> rows)
      backend.readArray(rows, 0, n * dim)
    }

object Gemma4WaveformEncoder:
  private val Batch   = 1024
  private val NormEps = 1e-6f
