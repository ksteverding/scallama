package scallama.audio

import scallama.{loop, sumOf}
import scallama.backend.{Activation, Backend, ByDistance, Loudness, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}
import Spectrogram.{Frame25ms as Frame, Hop, PaddedTransform as Transform}
import java.util.Arrays

/** The audio input of D1 Omni: a conformer over a spectrogram. Three convolutions make one
  * row of eight frames (80 ms). Every layer then has a feed-forward part, attention among all
  * rows, taking the distance between two rows into account, a convolution over the nine rows
  * around each row, and a second feed-forward part. It hears up to thirty seconds.
  *
  * This class holds what can be decided without a device. The encoder computes what llama.cpp
  * computes (MIT License; see NOTICE).
  */
final class D1OmniAudio(val file: GgufFile) extends AudioInput:
  require(file.get[String]("clip.audio.projector_type").contains(D1OmniAudio.Kind), "not the audio encoder of D1 Omni")

  val rate: Int       = AudioInput.SampleRate
  def rowSamples: Int = Stem.Reduction * Hop
  val bands: Int      = file[Int]("clip.audio.num_mel_bins")
  val width: Int      = file[Int]("clip.audio.embedding_length")
  val heads: Int      = file[Int]("clip.audio.attention.head_count")
  val layers: Int     = file[Int]("clip.audio.block_count")
  val dim: Int        = file.tensor("mm.a.mlp.3.weight").rows

  private[audio] val sampleLimit = 30 * rate
  override val longest: Option[Int] = Some(sampleLimit)

  /** A spectrogram shape that the stem cannot halve is refused when a recording is prepared,
    * not when the model is loaded for text.
    */
  override def refusal: Option[String] = AudioInput.stemRefusal(bands)

  /** Frames of 25 ms every 10 ms, each centred in a longer transform. Power is on a scale that
    * is linear for low pitches.
    */
  val spectrogram: Spectrogram = Spectrogram(Transform, Hop, Spectrogram.hannCentred(Frame, Transform), bands, rate, MelScale.Slaney, Loudness.LogPowerAnd(Math.pow(2.0, -24)))

  /** What is heard of a recording: its first thirty seconds, but at least half a second. */
  def heard(samples: Int): Int = Math.clamp(samples.toLong, rate / 2, sampleLimit)

  /** A row per eight frames, a frame per `Hop` samples. */
  def rows(samples: Int): Int = Stem.rows(heard(samples) / Hop)

  def encoder(backend: Backend): SoundEncoder = D1OmniAudioEncoder(this, backend)

object D1OmniAudio:
  val Kind = "d1omni_a"

  /** The fraction of the previous sample subtracted from every sample, which lifts the high pitches. */
  private[audio] val Emphasis = 0.97f

  private[audio] val NormEps = 1e-5f

/** Runs the encoder on `backend`. */
final class D1OmniAudioEncoder(val model: D1OmniAudio, val backend: Backend) extends WholeSoundEncoder(model.dim):
  import model.{bands, dim, file, heads, width}
  import D1OmniAudio.{Emphasis, NormEps as eps}
  import backend.{Buf, Weight}

  private val weights = WeightLoader[backend.type](backend, file)
  private val hearing = model.spectrogram.on(backend)
  private val headDim = width / heads
  private val hidden  = file.tensor("a.blk.0.ffn_up.weight").rows
  private val middle  = file.tensor("mm.a.mlp.1.weight").rows
  private val maxRows = model.rows(model.sampleLimit)

  private val stem = Stem[backend.type](backend, file, timeFirst = true, Activation.Relu, bands, maxRows)

  /** A matrix product with a bias. */
  private final class Linear(name: String):
    private val tensor = file.tensor(s"$name.weight")
    private val weight = weights.half(tensor, 0, tensor.rows)
    private val bias   = weights.vector(s"$name.bias")
    val out: Int       = tensor.rows
    def apply(in: Buf, n: Int, to: Buf): Unit =
      backend.matmul(in, n)(weight -> to)
      backend.addBias(to, bias, n, out)

  /** A normalization to zero mean and unit variance with a gain and a bias. */
  private final class Norm(name: String):
    private val (gain, bias) = (weights.vector(s"$name.weight"), weights.vector(s"$name.bias"))
    def apply(in: Buf, n: Int, size: Int, to: Buf): Unit = backend.layerNorm(in, gain, bias, n, size, eps, to)

  /** A feed-forward part: it adds half of what it computes. */
  private final class FeedForward(prefix: String, suffix: String):
    private val before     = Norm(s"$prefix.ffn_norm$suffix")
    private val (up, down) = (Linear(s"$prefix.ffn_up$suffix"), Linear(s"$prefix.ffn_down$suffix"))
    def apply(n: Int): Unit =
      before(x, n, width, h)
      up(h, n, wide)
      backend.activate(wide, n * hidden, Activation.Silu)
      down(wide, n, h)
      backend.scale(h, 0.5f, n * width)
      backend.add(x, h, n * width)

  private final class Layer(i: Int):
    private val prefix  = s"a.blk.$i"
    val (first, second) = (FeedForward(prefix, ""), FeedForward(prefix, "_1"))
    val (attnBefore, convBefore, after) = (Norm(s"$prefix.ln1"), Norm(s"$prefix.norm_conv"), Norm(s"$prefix.ln2"))
    val (wq, wk, wv, wo) = (Linear(s"$prefix.attn_q"), Linear(s"$prefix.attn_k"), Linear(s"$prefix.attn_v"), Linear(s"$prefix.attn_out"))
    /** The biases added to a query before it meets keys, and before it meets distances, one per head. */
    val (forKeys, forDistances) = (weights.vector(s"$prefix.pos_bias_u"), weights.vector(s"$prefix.pos_bias_v"))
    val ofDistance: Weight = weights.half(s"$prefix.linear_pos.weight")
    val (widen, narrow)    = (Linear(s"$prefix.conv_pw1"), Linear(s"$prefix.conv_pw2"))
    val kernel: Int        = Math.toIntExact(file.tensor(s"$prefix.conv_dw.weight").elems / width)
    // What follows the convolution scales and shifts every channel. That is put into the
    // convolution's taps and its bias.
    private val (convGain, convShift) = (Dequant.all(file.tensor(s"$prefix.conv_norm.weight")), Dequant.all(file.tensor(s"$prefix.conv_norm.bias")))
    val taps: Weight    = weights.vector(Dequant.all(file.tensor(s"$prefix.conv_dw.weight")).zipWithIndex.map((tap, i) => tap * convGain(i / kernel)))
    val tapBias: Weight = weights.vector(Dequant.all(file.tensor(s"$prefix.conv_dw.bias")).zipWithIndex.map((bias, c) => bias * convGain(c) + convShift(c)))

  private val x      = backend.allocRows(maxRows, width)
  private val h      = backend.allocRows(maxRows, Math.max(width, middle))
  private val wide   = backend.allocRows(maxRows, Math.max(hidden, middle))
  private val pair   = backend.allocRows(maxRows, Math.multiplyExact(2, width))
  private val q      = backend.allocRows(maxRows, width)
  private val k      = backend.allocRows(maxRows, width)
  private val v      = backend.allocRows(maxRows, width)
  private val asking = backend.allocRows(maxRows, width)
  private val apart  = backend.allocRows(maxRows, Math.multiplyExact(2, width))
  private val placed = backend.allocRows(maxRows, Math.multiplyExact(2, width))
  private val result = backend.allocRows(maxRows, dim)

  private val blocks = IArray.tabulate(model.layers)(Layer(_))
  private val (outNorm, outFirst, outSecond) = (Norm("mm.a.mlp.0"), Linear("mm.a.mlp.1"), Linear("mm.a.mlp.3"))
  /** A block after the projector that adds its result to the projector's output. */
  private val refine = Option.when(file.tensorOpt("mm.a.mlp.4.weight").isDefined)((Norm("mm.a.mlp.4"), Linear("mm.a.mlp.5"), Linear("mm.a.mlp.6")))

  protected def all(samples: Array[Float]): Array[Float] =
    val sound  = Arrays.copyOf(samples, model.heard(samples.length))
    val frames = sound.length / Hop
    val n      = stem.rows(frames)
    stem(spectrogram(sound, frames), frames, 0, n, x)

    // Sines and cosines of every distance between two rows; every row attends to all rows.
    backend.write(apart, D1OmniAudioEncoder.distances(n, width), (2 * n - 1) * width)
    val reach = ByDistance(heads, headDim, n, n, n - 1, (1.0 / Math.sqrt(headDim)).toFloat, None)
    for b <- blocks do
      b.first(n)
      b.attnBefore(x, n, width, h)
      b.wq(h, n, q)
      b.wk(h, n, k)
      b.wv(h, n, v)
      backend.matmul(apart, 2 * n - 1)(b.ofDistance -> placed)
      // A key's score has two parts: how well it fits the query, and how well the query fits
      // the distance from the key's row to its own. For each part, a bias is added to the query
      // for each head.
      backend.copy(q, 0, asking, 0, n * width)
      backend.addBias(q, b.forKeys, n, width)
      backend.addBias(asking, b.forDistances, n, width)
      backend.attendByDistance(q, asking, k, v, placed, n, reach, None, wide)
      b.wo(wide, n, h)
      backend.add(x, h, n * width)

      b.convBefore(x, n, width, h)
      // For each pair, the first is multiplied by the sigmoid of the second. The layer's taps
      // sum the results over the rows around each row (the middle tap is the row itself), and
      // the sum then goes through SiLU.
      b.widen(h, n, pair)
      backend.columns(pair, n, 2 * width, 0, width, q)
      backend.columns(pair, n, 2 * width, width, width, k)
      backend.gateBy(q, k, n * width, 1)
      backend.rowConv(q, n, width, b.taps, b.kernel, b.kernel / 2, v)
      backend.addBias(v, b.tapBias, n, width)
      backend.activate(v, n * width, Activation.Silu)
      b.narrow(v, n, h)
      backend.add(x, h, n * width)

      b.second(n)
      b.after(x, n, width, x)

    outNorm(x, n, width, x)
    outFirst(x, n, h)
    backend.activate(h, n * middle, Activation.GeluErf)
    outSecond(h, n, result)
    for (norm, first, second) <- refine do
      norm(result, n, dim, h)
      first(h, n, wide)
      backend.activate(wide, n * first.out, Activation.GeluErf)
      second(wide, n, h)
      backend.add(result, h, n * dim)
    read(result, n * dim)

  /** The spectrogram of `frames` frames of a recording. Each band is brought to zero mean and
    * unit variance over the recording.
    */
  private def spectrogram(sound: Array[Float], frames: Int): Array[Float] =
    // Half a transform of silence on each side, and every sample minus most of the sample before it.
    val padded = new Array[Float](sound.length + Transform)
    loop(sound.length)(i => padded(Transform / 2 + i) = if i == 0 then sound(0) else sound(i) - Emphasis * sound(i - 1))
    val heard = hearing(padded, frames)
    loop(bands)(band => settle(heard, band, frames))
    heard

  private def settle(heard: Array[Float], band: Int, frames: Int): Unit =
    val mean     = sumOf(frames)(t => heard(t * bands + band).toDouble) / frames
    val variance = sumOf(frames)(t => (heard(t * bands + band) - mean) * (heard(t * bands + band) - mean)) / Math.max(1, frames - 1)
    val scale    = 1.0 / (Math.sqrt(variance) + 1e-5)
    loop(frames)(t => heard(t * bands + band) = ((heard(t * bands + band) - mean) * scale).toFloat)

  private def read(from: Buf, elems: Int): Array[Float] =
    backend.readArray(from, 0, elems)

object D1OmniAudioEncoder:
  /** One row of `width` values for every distance between two of `n` rows, from `-(n - 1)`
    * up to `n - 1`. Each row holds sines and cosines of the distance, alternating, at wavelengths from 2π up.
    */
  private def distances(n: Int, width: Int): Array[Float] =
    Array.tabulate((2 * n - 1) * width) { i =>
      val (row, at) = (i / width, i % width)
      val angle     = (row - (n - 1)) * Math.exp(-(Math.log(10000.0) / width) * (at / 2 * 2))
      (if at % 2 == 0 then Math.sin(angle) else Math.cos(angle)).toFloat
    }
