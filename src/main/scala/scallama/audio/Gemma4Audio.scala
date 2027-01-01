package scallama.audio

import scallama.Sizes
import scallama.backend.{Activation, Backend, ByDistance, Clamped, Loudness, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}
import Spectrogram.{Hop, PaddedTransform as Transform}
import java.util.Arrays

/** The audio input of the small Gemma 4 models: an encoder over a spectrogram. Two
  * convolutions make one row of four frames (40 ms). Every layer then has a feed-forward
  * part, attention to the rows of the last half second with their distance taken into
  * account, a convolution over the last five rows, and a second feed-forward part. A
  * recording is heard in segments of thirty seconds, each on its own.
  *
  * This class holds what can be decided without a device. The encoder computes what llama.cpp
  * computes (MIT License; see NOTICE).
  */
final class Gemma4Audio(val file: GgufFile) extends AudioInput:
  require(file.get[String]("clip.audio.projector_type").contains(Gemma4Audio.Kind), "not the audio encoder of Gemma 4")
  import Gemma4Audio.*

  val rate: Int   = AudioInput.SampleRate
  def rowSamples: Int = 4 * Hop
  val bands: Int  = file[Int]("clip.audio.num_mel_bins")
  val width: Int  = file[Int]("clip.audio.embedding_length")
  val heads: Int  = file[Int]("clip.audio.attention.head_count")
  val layers: Int = file[Int]("clip.audio.block_count")
  val dim: Int    = file.tensor("mm.a.input_projection.weight").rows

  /** Frames of 20 ms every 10 ms, each padded with zeros to the length of the transform.
    * Magnitudes are on a logarithmic scale throughout.
    */
  val spectrogram: Spectrogram = Spectrogram(Transform, Hop, Spectrogram.hann(Frame, Transform), bands, rate, MelScale.Htk, Loudness.LogMagnitude(1e-3))

  /** The segments a recording of `samples` samples is heard in, and how many samples each has. */
  def stretches(samples: Int): Seq[Int] = (0 until samples by Stretch * rate).map(from => Math.min(Stretch * rate, samples - from))

  /** Frames of the spectrogram of a segment. It begins half a frame before the sound. */
  def frames(samples: Int): Int = (samples + Frame / 2 - (Frame + 1)) / Hop + 1

  /** Rows of a segment of `frames` frames: halved twice, rounded up. */
  def rowsOf(frames: Int): Int = (frames + 3) / 4

  def rows(samples: Int): Int = stretches(samples).map(n => rowsOf(frames(n))).sum

  override def shortest: Int = Frame + 1

  def encoder(backend: Backend): SoundEncoder = Gemma4AudioEncoder(this, backend)

object Gemma4Audio:
  val Kind = "gemma4a"

  private[audio] val Frame = 320

  /** Seconds of sound heard at a time. */
  private[audio] val Stretch = 30

  /** A row attends to itself and this many rows before it, less one. */
  private[audio] val Reach = 12

  /** No score of attention exceeds this. */
  private[audio] val ScoreCap = 50.0

  private[audio] val NormEps = 1e-6f

/** Runs the encoder on `backend`. */
final class Gemma4AudioEncoder(val model: Gemma4Audio, val backend: Backend) extends WholeSoundEncoder(model.dim):
  import model.{bands, dim, file, heads, width}
  import Gemma4Audio.{Frame, NormEps as eps, Reach, ScoreCap}
  import backend.{Buf, Weight}

  private val weights = WeightLoader[backend.type](backend, file)
  private val hearing = model.spectrogram.on(backend)
  private val headDim = width / heads
  /** A row attends to itself and the rows before it within reach; no score exceeds the cap. */
  private val reach   = ByDistance(heads, headDim, Reach - 1, 0, 0, 1f, Some(ScoreCap.toFloat))
  private val hidden  = file.tensor("a.blk.0.ffn_up.weight").rows
  private val outer   = file.tensor("a.pre_encode.out.weight").rows
  private val maxRows = model.rowsOf(model.frames(Gemma4Audio.Stretch * model.rate))

  private val x       = backend.allocRows(maxRows, Math.max(width, outer))
  private val h       = backend.allocRows(maxRows, Math.max(width, outer))
  private val wide    = backend.allocRows(maxRows, hidden)
  private val pair    = backend.allocRows(maxRows, Math.multiplyExact(2, width))
  private val q       = backend.allocRows(maxRows, width)
  private val k       = backend.allocRows(maxRows, width)
  private val v       = backend.allocRows(maxRows, width)
  private val bounded = backend.allocRows(maxRows, hidden)
  private val result  = backend.allocRows(maxRows, dim)

  private def gain(name: String): Weight = weights.vector(s"$name.weight")
  private def clamped(name: String): Clamped[backend.type] =
    val tensor = file.tensor(s"$name.weight")
    Clamped[backend.type](backend, file, name)(weights.half(tensor, 0, tensor.rows), tensor.rows, bounded)

  /** One of the two convolutions at the beginning, with the norm over its channels that follows it. */
  private final class StemConvolution(i: Int):
    val conv = Downsampling[backend.type](backend, file, s"a.conv1d.$i", timeFirst = true)
    val gain: Weight = weights.vector(s"a.conv1d.$i.norm.weight")
    val still: Weight = weights.vector(new Array[Float](conv.out))

  /** A feed-forward part: it adds half of what it computes. */
  private final class FeedForward(prefix: String, suffix: String):
    private val (before, after) = (gain(s"$prefix.ffn_norm$suffix"), gain(s"$prefix.ffn_post_norm$suffix"))
    private val (up, down)      = (clamped(s"$prefix.ffn_up$suffix"), clamped(s"$prefix.ffn_down$suffix"))
    def apply(n: Int): Unit =
      backend.rmsNorm(x, before, n, width, eps, h)
      up(h, n, width, wide)
      backend.activate(wide, n * hidden, Activation.Silu)
      down(wide, n, hidden, h)
      backend.rmsNorm(h, after, n, width, eps, h)
      backend.scale(h, 0.5f, n * width)
      backend.add(x, h, n * width)

  private final class Layer(i: Int):
    private val prefix = s"a.blk.$i"
    val (first, second) = (FeedForward(prefix, ""), FeedForward(prefix, "_1"))
    val (wq, wk, wv, wo) = (clamped(s"$prefix.attn_q"), clamped(s"$prefix.attn_k"), clamped(s"$prefix.attn_v"), clamped(s"$prefix.attn_out"))
    val (attnBefore, attnAfter) = (gain(s"$prefix.attn_pre_norm"), gain(s"$prefix.attn_post_norm"))
    /** What the values of a query's head are multiplied by. */
    val queryGain: Weight = weights.vector(Dequant.all(file.tensor(s"$prefix.per_dim_scale.weight")).map(s => (s / Math.sqrt(headDim) / Math.log(2.0)).toFloat))
    // In the files, the norm in front of the convolution has the name of the one inside it,
    // and the other way round.
    val convBefore: Weight       = gain(s"$prefix.conv_norm")
    val convGain: Weight         = gain(s"$prefix.norm_conv")
    val (widen, narrow)          = (clamped(s"$prefix.conv_pw1"), clamped(s"$prefix.conv_pw2"))
    val kernel: Int              = Math.toIntExact(file.tensor(s"$prefix.conv_dw.weight").elems / width)
    val taps: Weight             = weights.vector(s"$prefix.conv_dw.weight")
    val after: Weight            = gain(s"$prefix.ln2")
    /** What a query adds to its score for a key `distance` rows back: `Reach + 1` rows. */
    val distances: Buf =
      val made = backend.alloc(Sizes.elements(Reach + 1, width))
      backend.write(h, Gemma4AudioEncoder.distances(Reach + 1, width), (Reach + 1) * width)
      backend.matmul(h, Reach + 1)(weights.half(s"$prefix.attn_k_rel.weight") -> made)
      made

  private val stems  = IArray.tabulate(2)(StemConvolution(_))
  // The spectrogram of a segment and the two grids made of it.
  private val grids =
    val frames = model.frames(Gemma4Audio.Stretch * model.rate)
    val sizes  = stems.toIndexedSeq.scanLeft((frames, bands, 1))((grid, stem) => ((grid(0) + 1) / 2, (grid(1) + 1) / 2, stem.conv.out))
    sizes.map((time, pitch, channels) => backend.alloc(Sizes.elements(time, pitch, channels)))
  private val enter  = weights.float32("a.input_projection.weight")
  private val blocks = IArray.tabulate(model.layers)(Layer(_))
  private val (leave, leaveBias) = (clamped("a.pre_encode.out"), weights.vector("a.pre_encode.out.bias"))
  private val unitGain = weights.ones(outer)
  private val softGain = file.tensorOpt("mm.a.soft_emb_norm.weight").map(t => weights.vector(Dequant.all(t)))
  private val project  = clamped("mm.a.input_projection")

  protected def all(samples: Array[Float]): Array[Float] =
    val starts = model.stretches(samples.length).scanLeft(0)(_ + _)
    model.stretches(samples.length).zip(starts).toArray.flatMap((length, from) => stretch(Arrays.copyOfRange(samples, from, from + length)))

  /** The rows of a segment of at most thirty seconds. */
  private def stretch(samples: Array[Float]): Array[Float] =
    // Half a frame of silence in front, and behind as much as the last frame's transform reads.
    val frames = model.frames(samples.length)
    val padded = new Array[Float](Math.max((frames - 1) * Hop + Transform, samples.length + Frame / 2))
    System.arraycopy(samples, 0, padded, Frame / 2, samples.length)
    val heard = hearing(padded, frames)

    // Two convolutions. Each output is normalized over its channels, and all values below
    // zero are set to zero. The layers begin with the channels of all pitches of a row side
    // by side.
    backend.write(grids(0), heard, frames * bands)
    val (n, _) = stems.indices.foldLeft((frames, bands)) { case ((time, pitch), i) =>
      val (stem, made) = (stems(i), ((time + 1) / 2, (pitch + 1) / 2))
      val cells        = made(0) * made(1)
      stem.conv(grids(i), time, pitch, -1, made(0), grids(i + 1))
      backend.layerNorm(grids(i + 1), stem.gain, stem.still, cells, stem.conv.out, eps, grids(i + 1))
      backend.activate(grids(i + 1), cells * stem.conv.out, Activation.Relu)
      made
    }
    backend.matmul(grids(2), n)(enter -> x)

    for b <- blocks do
      b.first(n)
      backend.rmsNorm(x, b.attnBefore, n, width, eps, h)
      b.wq(h, n, width, q)
      b.wk(h, n, width, k)
      b.wv(h, n, width, v)
      backend.scale(k, Gemma4AudioEncoder.KeyScale, n * width)
      backend.attendByDistance(q, q, k, v, b.distances, n, reach, Some(b.queryGain), wide)
      b.wo(wide, n, width, h)
      backend.residual(x, h, n, width, Some(b.attnAfter), eps)

      backend.rmsNorm(x, b.convBefore, n, width, eps, h)
      // Each pair becomes its first value times the sigmoid of the second. The layer's taps
      // then sum those values over the last rows (the last tap is for the row itself), and the
      // result is normalized and passed through SiLU.
      b.widen(h, n, width, pair)
      backend.columns(pair, n, 2 * width, 0, width, q)
      backend.columns(pair, n, 2 * width, width, width, k)
      backend.gateBy(q, k, n * width, 1)
      backend.rowConv(q, n, width, b.taps, b.kernel, b.kernel - 1, v)
      backend.rmsNorm(v, b.convGain, n, width, eps, v)
      backend.activate(v, n * width, Activation.Silu)
      b.narrow(v, n, width, h)
      backend.add(x, h, n * width)

      b.second(n)
      backend.rmsNorm(x, b.after, n, width, eps, x)

    leave(x, n, width, h)
    backend.addBias(h, leaveBias, n, outer)
    backend.rmsNorm(h, softGain.getOrElse(unitGain), n, outer, eps, h)
    project(h, n, outer, result)
    backend.readArray(result, 0, n * dim)

object Gemma4AudioEncoder:
  /** What keys are multiplied by. */
  private val KeyScale = (Math.log(1.0 + Math.E) / Math.log(2.0)).toFloat

  /** One row of `width` values for each distance from 0 to `count - 1`. Each value is a sine
    * or cosine of the distance at a wavelength from 2π to 10,000 · 2π.
    */
  private def distances(count: Int, width: Int): Array[Float] =
    val half = width / 2
    val step = Math.log(10000.0) / Math.max(half - 1, 1)
    Array.tabulate(count * width) { i =>
      val (distance, at) = (i / width, i % width)
      val angle          = distance * Math.exp(-(at % half) * step)
      (if at < half then Math.sin(angle) else Math.cos(angle)).toFloat
    }
