package scallama.audio

import scallama.loop
import scallama.backend.{Activation, Backend, Loudness, MemorySize, RopePairing, Span, WeightLoader}
import scallama.gguf.GgufFile
import java.util.Arrays

/** The audio input of LFM3: an encoder over a spectrogram, built like the language model
  * itself. Three convolutions make one row of eight frames (80 ms). The layers are then either
  * a short convolution over the last rows or attention over the rows of the last few seconds,
  * each followed by a feed-forward part. Nothing in the encoder looks at later frames.
  *
  * This class holds what can be decided without a device. The encoder computes the same thing
  * as llama.cpp (MIT License; see NOTICE).
  */
final class Lfm3Audio(val file: GgufFile) extends AudioInput:
  require(file.get[String]("clip.audio.projector_type").contains(Lfm3Audio.Kind), "not the audio encoder of LFM3")
  import Spectrogram.{Frame25ms as Frame, Hop}

  val rate: Int      = AudioInput.SampleRate
  def rowSamples: Int = Stem.Reduction * Hop
  val bands: Int     = file[Int]("clip.audio.num_mel_bins")
  val width: Int     = file[Int]("clip.audio.embedding_length")
  val heads: Int     = file[Int]("clip.audio.attention.head_count")
  val kvHeads: Int   = file.get[Int]("clip.audio.attention.head_count_kv").getOrElse(heads)
  val layers: Int    = file[Int]("clip.audio.block_count")
  val window: Int    = file[Int]("clip.audio.window_size")
  val normEps: Float = file.get[Float]("clip.audio.attention.layer_norm_epsilon").getOrElse(1e-5f)
  val dim: Int       = file.tensor("mm.a.mlp.3.weight").rows

  /** If the stem cannot halve the shape of the spectrogram, the recording is refused when it
    * is prepared, not when the model is loaded for text.
    */
  override def refusal: Option[String] = AudioInput.stemRefusal(bands)

  /** Frames of 25 ms every 10 ms; power on a scale that is linear for low pitches. */
  val spectrogram: Spectrogram = Spectrogram(Frame, Hop, Spectrogram.hann(Frame, Frame), bands, rate, MelScale.Slaney, Loudness.LogPower(1e-12))

  /** A recording padded with silence so that its last frame is complete. */
  def padded(samples: Array[Float]): Array[Float] = Arrays.copyOf(samples, paddedLength(samples.length))

  private def paddedLength(samples: Int): Int = if samples <= Frame then Frame else samples + (Hop - (samples - Frame) % Hop) % Hop

  /** Rows of `frames` frames: halved three times, rounded up. */
  def rowsOf(frames: Int): Int = Stem.rows(frames)

  def rows(samples: Int): Int = rowsOf(spectrogram.frames(paddedLength(samples)))

  def encoder(backend: Backend): SoundEncoder = Lfm3AudioEncoder(this, backend)

object Lfm3Audio:
  val Kind = "lfm3a"

  /** The encoder's rotary frequencies fall from 1 towards 1 divided by this base. */
  private[audio] val RotaryBase = 1e6

  /** The epsilon of the norm just before the projector; it is not the encoder's epsilon. */
  private[audio] val ProjectorEps = 1e-5f

  /** The number of rows the encoder produces at once. A row depends on a limited number of rows
    * before it (`Lfm3AudioEncoder.lead`), so a long recording is processed in overlapping
    * parts. Each part begins that many rows before the first row that is wanted from it.
    */
  private[audio] val Part = 256

/** Runs the encoder on `backend`. */
final class Lfm3AudioEncoder(val model: Lfm3Audio, val backend: Backend) extends WholeSoundEncoder(model.dim):
  import model.{bands, dim, file, heads, kvHeads, normEps as eps, width, window}
  import Lfm3Audio.{Part, ProjectorEps, RotaryBase}
  import backend.Weight

  private val weights = WeightLoader[backend.type](backend, file)
  private val hearing = model.spectrogram.on(backend)
  private val headDim = width / heads
  private val hidden  = file.tensor("a.blk.0.ffn_up.weight").rows
  private val middle  = file.tensor("mm.a.mlp.1.weight").rows

  private def matrix(name: String): Weight = weights.half(s"$name.weight")
  private def gain(name: String): Weight   = weights.vector(s"$name.weight")
  private def bias(name: String): Weight   = weights.vector(s"$name.bias")

  /** What lets the rows see each other in a layer. */
  private enum Mixer:
    /** @param slot which of the cache's layers this one has */
    case Attention(slot: Int, q: Weight, k: Weight, v: Weight, out: Weight, qNorm: Weight, kNorm: Weight)
    /** @param slot which of the memory's layers this one has */
    case Convolution(slot: Int, in: Weight, taps: Weight, kernel: Int, out: Weight)

  private val convolving = IArray.tabulate(model.layers)(i => file.tensorOpt(s"a.blk.$i.conv_dw.weight").isDefined)

  private final class Layer(i: Int):
    private def name(part: String) = s"a.blk.$i.$part"
    val mixer: Mixer =
      if convolving(i) then
        val taps = file.tensor(name("conv_dw.weight"))
        Mixer.Convolution(convolving.take(i).count(identity), matrix(name("conv_pw1")), weights.float32(taps.name), taps.cols, matrix(name("conv_pw2")))
      else
        Mixer.Attention(convolving.take(i).count(!_), matrix(name("attn_q")), matrix(name("attn_k")), matrix(name("attn_v")), matrix(name("attn_out")), gain(name("attn_q_norm")), gain(name("attn_k_norm")))
    val (before, ffnBefore) = (gain(name("ln1")), gain(name("ln2")))
    val (up, gate, down)    = (matrix(name("ffn_up")), matrix(name("ffn_gate")), matrix(name("ffn_down")))

  private val blocks = IArray.tabulate(model.layers)(Layer(_))
  private val kernel = blocks.collectFirst(b => b.mixer match { case c: Mixer.Convolution => c.kernel }).getOrElse(1)

  /** How many earlier rows a row depends on. In each attention layer it depends on the rows in
    * its window; in each convolution layer it depends on the rows under its taps.
    */
  private val lead =
    val taps = convolving.count(identity) * (kernel - 1L)
    Math.toIntExact(taps + convolving.count(!_) * (window - 1L))
  private val maxRows = Math.addExact(Part, lead)

  private val stem = Stem[backend.type](backend, file, timeFirst = false, Activation.Silu, bands, maxRows)
  private val postNorm           = gain("a.post_ln")
  private val (outGain, outBias) = (gain("mm.a.mlp.0"), bias("mm.a.mlp.0"))
  private val (first, firstBias)   = (matrix("mm.a.mlp.1"), bias("mm.a.mlp.1"))
  private val (second, secondBias) = (matrix("mm.a.mlp.3"), bias("mm.a.mlp.3"))

  private val frequencies = Array.tabulate(headDim / 2)(pair => Math.pow(RotaryBase, -2.0 * pair / headDim))

  private val x      = backend.allocRows(maxRows, width)
  private val h      = backend.allocRows(maxRows, Math.max(width, middle))
  private val q      = backend.allocRows(maxRows, width)
  private val k      = backend.allocRows(maxRows, width)
  private val v      = backend.allocRows(maxRows, width)
  private val three  = backend.allocRows(maxRows, Math.multiplyExact(3, width))
  private val wide   = backend.allocRows(maxRows, Math.max(hidden, middle))
  private val gated  = backend.allocRows(maxRows, hidden)
  private val result = backend.allocRows(maxRows, dim)
  private val cache  = backend.kvCache(maxRows, Seq.fill(convolving.count(!_))(Math.multiplyExact(kvHeads, headDim)))
  private val memory = backend.memory(convolving.count(identity), MemorySize.convolution(kernel, width))

  protected def all(samples: Array[Float]): Array[Float] =
    val sound  = model.padded(samples)
    val frames = model.spectrogram.frames(sound.length)
    val heard  = hearing(sound, frames)
    loop(heard.length)(i => heard(i) = (heard(i) + 4f) / 4f)
    val rows = model.rowsOf(frames)
    (0 until rows by Part).toArray.flatMap { wanted =>
      val from = Math.max(0, wanted - lead)
      val made = part(heard, frames, from, Math.min(rows, wanted + Part))
      if from == wanted then made else Arrays.copyOfRange(made, (wanted - from) * dim, made.length)
    }

  /** Rows `from until until` of a recording, as if it began at row `from`. */
  private def part(heard: Array[Float], frames: Int, from: Int, until: Int): Array[Float] =
    val n = until - from
    stem(heard, frames, from, until, x)
    backend.clear(memory)
    val span = Span(0, n, 0)
    for b <- blocks do
      backend.rmsNorm(x, b.before, n, width, eps, h)
      b.mixer match
        case Mixer.Attention(slot, wq, wk, wv, out, qNorm, kNorm) =>
          backend.matmul(h, n)(wq -> q, wk -> k, wv -> v)
          backend.attend(
            q, k, v, wide, slot, Seq(backend.Sequence(cache, span, None)), heads, kvHeads, headDim,
            frequencies, RopePairing.SplitHalf, Some(qNorm), Some(kNorm), None, eps, (1.0 / Math.sqrt(headDim)).toFloat, window,
          )
          backend.matmul(wide, n)(out -> h)
        case Mixer.Convolution(slot, in, taps, kernel, out) =>
          backend.matmul(h, n)(in -> three)
          backend.shortConv(three, Seq(backend.Continued(memory, span)), slot, taps, width, kernel, wide)
          backend.matmul(wide, n)(out -> h)
      backend.add(x, h, n * width)
      backend.rmsNorm(x, b.ffnBefore, n, width, eps, h)
      backend.matmul(h, n)(b.up -> wide, b.gate -> gated)
      backend.gated(gated, wide, n * hidden, Activation.Silu)
      backend.matmul(gated, n)(b.down -> h)
      backend.add(x, h, n * width)

    backend.rmsNorm(x, postNorm, n, width, eps, x)
    backend.layerNorm(x, outGain, outBias, n, width, ProjectorEps, x)
    backend.matmul(x, n)(first -> h)
    backend.addBias(h, firstBias, n, middle)
    backend.activate(h, n * middle, Activation.GeluErf)
    backend.matmul(h, n)(second -> result)
    backend.addBias(result, secondBias, n, dim)
    backend.readArray(result, 0, n * dim)
