package scallama.audio

import scallama.loop
import scallama.backend.{Activation, Backend, MemorySize, RopePairing, Span, WeightLoader}
import scallama.gguf.{Dequant, GgufFile, TensorInfo}

/** The voice of LFM3-Audio: how the model speaks. A frame of speech (80 ms) is twelve codes,
  * one from each of twelve codebooks. A small transformer, the code head, proposes them from
  * the language model's state, a few at a time; a codec turns frames of codes into the
  * spectrum of the sound, which is transformed back into a waveform.
  *
  * This class holds what can be decided without a device. Both parts compute what llama.cpp
  * computes (MIT License; see NOTICE).
  */
final class Lfm3Voice(val file: GgufFile):
  require(file.get[String]("clip.gen.audio.projector_type").contains(Lfm3Voice.Kind), "not the voice of LFM3")
  private def setting(name: String) = s"clip.gen.audio.$name"

  /** Codebooks, and codes in each; the last code of a codebook says that the speech is over. */
  val codebooks: Int = file.tensor("a.gen.code.embd.weight").shape(0)
  val codes: Int     = file.tensor("a.gen.code.embd.weight").shape(1)
  val endCode: Int   = codes - 1

  val width: Int     = file[Int](setting("embedding_length"))
  val heads: Int     = file[Int](setting("attention.head_count"))
  val kvHeads: Int   = file[Int](setting("attention.head_count_kv"))
  val layers: Int    = file[Int](setting("block_count"))
  val normEps: Float = file.get[Float](setting("attention.layer_norm_epsilon")).getOrElse(1e-5f)

  /** How codes are drawn, as the model's makers recommend. */
  val temperature: Float = file.get[Float](setting("sampling.temp")).getOrElse(0.4f)
  val topK: Int          = file.get[Int](setting("sampling.top_k")).getOrElse(0)
  val penalty: Float     = file.get[Float](setting("sampling.penalty_repeat")).getOrElse(1.2f)
  val penaltyFrames: Int = file.get[Int](setting("sampling.penalty_last_n")).getOrElse(64)

  /** Samples per second of the speech. */
  val rate: Int = Lfm3Voice.Rate

  def speaker(backend: Backend): Lfm3Speaker = Lfm3Speaker(this, backend)

object Lfm3Voice:
  val Kind = "lfm3a_gen"

  /** The voice in a file, if it has one. */
  def open(file: GgufFile): Option[Lfm3Voice] =
    Option.when(file.get[String]("clip.gen.audio.projector_type").contains(Kind))(Lfm3Voice(file))

  /** The languages the model reads out, by their codes, as its own template names them. */
  private val Languages = Map(
    "ar" -> "Arabic", "da" -> "Danish", "de" -> "German", "el" -> "Greek", "en" -> "American English", "en-us" -> "American English",
    "en-gb" -> "British English", "fi" -> "Finnish", "fr" -> "French", "he" -> "Hebrew", "it" -> "Italian", "ja" -> "Japanese",
    "ko" -> "Korean", "nl" -> "Dutch", "pl" -> "Polish", "pt" -> "Portuguese", "es" -> "Spanish", "sv" -> "Swedish", "tr" -> "Turkish", "zh" -> "Chinese",
  )

  /** The prompt that makes the model read `text` out, as the file's template for it writes
    * it (without the token a text begins with): in a language, by its code or its name, and
    * in a female or a male voice.
    */
  def readOut(text: String, voice: String, language: String): String =
    readOutPrompt(text, voice, language).text

  private[scallama] def readOutPrompt(text: String, voice: String, language: String): scallama.tokenizer.PromptText =
    import scallama.tokenizer.PromptText.*
    val spoken = Languages.getOrElse(language.toLowerCase, language)
    val by     = Some(voice.toLowerCase).filter(Set("female", "male")).getOrElse("female")
    pt"<|im_start|>system\nPerform TTS in $spoken using a $by voice.<|im_end|>\n<|im_start|>user\n$text<|im_end|>\n<|im_start|>assistant\n<|audio_start|>"

  /** Codebooks whose codes are drawn after each pass of the code head. */
  val Schedule: Seq[Int] = Seq(4, 4, 4)

  private[audio] val Rate = 24000

  /** The codec's spectrum: frames of `Transform` samples every `Hop`, `Stack` per frame of codes. */
  private[audio] val Transform = 1280
  private[audio] val Hop       = 320
  private[audio] val Stack     = 6

  /** Positions the codec's attention looks back over, its own included. */
  private[audio] val Window = 30

  /** The frequencies of the rotary positions fall from one to one over this. */
  private[audio] val RotaryBase = 1e6

  /** Frames of codes the codec turns into sound in one go, and at most in one piece of speech. */
  private[audio] val Part      = 32
  private[audio] val MaxFrames = 2048

/** The code head and the codec on `backend`. */
final class Lfm3Speaker(val model: Lfm3Voice, val backend: Backend) extends scallama.Voice:
  import model.{file, heads, kvHeads, normEps as eps, width}
  import Lfm3Voice.{Hop, MaxFrames, Part, RotaryBase, Stack, Transform, Window}
  import backend.{Buf, Weight}

  def codebooks: Int = model.codebooks
  def codes: Int     = model.codes
  def endCode: Int   = model.endCode
  def rate: Int      = model.rate
  def temperature: Float = model.temperature
  def topK: Int          = model.topK
  def penalty: Float     = model.penalty
  def penaltyFrames: Int = model.penaltyFrames

  private val weights = WeightLoader[backend.type](backend, file)
  private def matrix(name: String): Weight = weights.half(s"$name.weight")
  private def gain(name: String): Weight   = weights.vector(s"$name.weight")
  private def bias(name: String): Weight   = weights.vector(s"$name.bias")
  private def frequencies(headDim: Int)    = Array.tabulate(headDim / 2)(pair => Math.pow(RotaryBase, -2.0 * pair / headDim))

  // ---- the code head ----

  private val headDim = width / heads
  private val hidden  = file.tensor("a.gen.code.blk.0.ffn_up.weight").rows
  private val state   = file.tensor("a.gen.code.proj_in.weight").cols

  private final class HeadLayer(i: Int):
    private def name(part: String) = s"a.gen.code.blk.$i.$part"
    val (q, k, v, out)      = (matrix(name("attn_q")), matrix(name("attn_k")), matrix(name("attn_v")), matrix(name("attn_out")))
    val (qNorm, kNorm)      = (gain(name("attn_q_norm")), gain(name("attn_k_norm")))
    val gate: Weight        = matrix(name("attn_gate"))
    val (before, ffnBefore) = (gain(name("ln1")), gain(name("ln2")))
    val (up, gateUp, down)  = (matrix(name("ffn_up")), matrix(name("ffn_gate")), matrix(name("ffn_down")))

  private val headLayers = IArray.tabulate(model.layers)(HeadLayer(_))
  private val (spread, spreadBias) = (matrix("a.gen.code.proj_in"), bias("a.gen.code.proj_in"))
  private val outNorm = gain("a.gen.code.output_norm")
  // Per codebook: the gain of its last norm, and its codes' embeddings, which also score them.
  private val embeddings = file.tensor("a.gen.code.embd.weight")
  private val perCode    = TensorInfo(embeddings.name, IArray(codebooks * codes, width), embeddings.tpe, embeddings.data)
  private val scoring    = IndexedSeq.tabulate(codebooks)(cb => weights.half(perCode, cb * codes, codes))
  private val lastGains  =
    val all = Dequant.all(file.tensor("a.gen.code.head_norm.weight"))
    IndexedSeq.tabulate(codebooks)(cb => weights.vector(all.slice(cb * width, (cb + 1) * width)))
  private val masked   = Dequant.all(file.tensor("a.gen.code.mask_embd"))
  private val feedback = file.tensor("a.gen.code.out_embd.weight")
  private val headFrequencies = frequencies(headDim)

  private val hx     = backend.alloc(codebooks * Math.max(width, state))
  private val hh     = backend.alloc(codebooks * width)
  private val hq     = backend.alloc(codebooks * width)
  private val hk     = backend.alloc(codebooks * width)
  private val hv     = backend.alloc(codebooks * width)
  private val hGate  = backend.alloc(codebooks * heads)
  private val hWide  = backend.alloc(codebooks * hidden)
  private val hGated = backend.alloc(codebooks * hidden)
  private val one    = backend.alloc(width)
  private val scores = backend.alloc(codes)
  private val headCache = backend.kvCache(codebooks, Seq.fill(model.layers)(kvHeads * headDim))

  /** What the code head makes of the language model's `state` and the codes of the frame that
    * are known so far (-1 for one that is not): a score for every code of every codebook,
    * codebook after codebook. The codebooks see each other in both directions.
    */
  def propose(from: Array[Float], known: Array[Int]): Array[Float] =
    // One position per codebook: its share of the state, and the embedding of its code or of
    // a code not yet known.
    backend.write(hx, from, state)
    backend.matmul(hx, 1)(spread -> hh)
    backend.addBias(hh, spreadBias, 1, codebooks * width)
    val rows = new Array[Float](codebooks * width)
    backend.read(hh, 0, rows)
    val embedding = new Array[Float](width)
    loop(codebooks) { cb =>
      if known(cb) >= 0 then Dequant.row(perCode, cb * codes + known(cb), embedding)
      val added = if known(cb) >= 0 then embedding else masked
      loop(width)(d => rows(cb * width + d) += added(d))
    }
    backend.write(hx, rows, rows.length)

    val (n, span) = (codebooks, Span(0, codebooks, 0, causal = false))
    for (layer, i) <- headLayers.zipWithIndex do
      backend.rmsNorm(hx, layer.before, n, width, eps, hh)
      backend.matmul(hh, n)(layer.q -> hq, layer.k -> hk, layer.v -> hv, layer.gate -> hGate)
      backend.attend(
        hq, hk, hv, hWide, i, Seq(backend.Sequence(headCache, span, None)), heads, kvHeads, headDim,
        headFrequencies, RopePairing.SplitHalf, Some(layer.qNorm), Some(layer.kNorm), None, eps, (1.0 / Math.sqrt(headDim)).toFloat, Int.MaxValue,
      )
      backend.gateBy(hWide, hGate, n * heads, headDim)
      backend.matmul(hWide, n)(layer.out -> hh)
      backend.add(hx, hh, n * width)
      backend.rmsNorm(hx, layer.ffnBefore, n, width, eps, hh)
      backend.matmul(hh, n)(layer.up -> hWide, layer.gateUp -> hGated)
      backend.gated(hGated, hWide, n * hidden, Activation.Silu)
      backend.matmul(hGated, n)(layer.down -> hh)
      backend.add(hx, hh, n * width)

    backend.rmsNorm(hx, outNorm, n, width, eps, hx)
    val all = new Array[Float](codebooks * codes)
    val of  = new Array[Float](codes)
    loop(codebooks) { cb =>
      backend.copy(hx, cb * width, one, 0, width)
      backend.rmsNorm(one, lastGains(cb), 1, width, eps, one, 0)
      backend.matmul(one, 1)(scoring(cb) -> scores)
      backend.read(scores, 0, of)
      System.arraycopy(of, 0, all, cb * codes, codes)
    }
    all

  /** What the language model is given in place of a token after a frame of codes: the sum of
    * what its codes mean to it.
    */
  def said(frame: Array[Int]): Array[Float] =
    val (sum, row) = (new Array[Float](feedback.cols), new Array[Float](feedback.cols))
    loop(codebooks) { cb =>
      Dequant.row(feedback, cb * codes + frame(cb), row)
      loop(sum.length)(d => sum(d) += row(d))
    }
    sum

  // ---- the codec ----

  private val levels  = Dequant.all(file.tensor("a.gen.wav.quant.first.codebook.weight"))
  private val level   = levels.length / (codes - 1)
  private val cWidth  = file.tensor("a.gen.wav.tfm.in_proj.weight").rows
  private val cMiddle = file.tensor("a.gen.wav.quant.first.out_proj.weight").rows
  private val bins    = Transform / 2 + 1
  private val (fromCodes, fromCodesBias) = (weights.float32("a.gen.wav.quant.first.out_proj.weight"), bias("a.gen.wav.quant.first.out_proj"))
  private val (enter, enterBias)         = (matrix("a.gen.wav.tfm.in_proj"), bias("a.gen.wav.tfm.in_proj"))
  private val (leave, leaveBias)         = (matrix("a.gen.wav.tfm.out_proj"), bias("a.gen.wav.tfm.out_proj"))
  private val codecNorm                  = gain("a.gen.wav.tfm.output_norm")
  private val codecLayers                = (0 until 64).takeWhile(i => file.tensorOpt(s"a.gen.wav.tfm.blk.$i.ln1.weight").isDefined).length
  private val convolving                 = IArray.tabulate(codecLayers)(i => file.tensorOpt(s"a.gen.wav.tfm.blk.$i.conv_dw.weight").isDefined)

  /** What lets the positions see each other in a layer of the codec. */
  private enum Mixer:
    case Attention(slot: Int, q: Weight, k: Weight, v: Weight, out: Weight, qNorm: Weight, kNorm: Weight, gate: Weight, heads: Int, kvHeads: Int, headDim: Int)
    case Convolution(slot: Int, in: Weight, taps: Weight, kernel: Int, out: Weight)

  private final class CodecLayer(i: Int):
    private def name(part: String) = s"a.gen.wav.tfm.blk.$i.$part"
    val mixer: Mixer =
      if convolving(i) then
        val taps = file.tensor(name("conv_dw.weight"))
        Mixer.Convolution(convolving.take(i).count(identity), matrix(name("conv_pw1")), weights.float32(taps.name), taps.cols, matrix(name("conv_pw2")))
      else
        val per = file.tensor(name("attn_q_norm.weight")).cols
        Mixer.Attention(
          convolving.take(i).count(!_), matrix(name("attn_q")), matrix(name("attn_k")), matrix(name("attn_v")), matrix(name("attn_out")),
          gain(name("attn_q_norm")), gain(name("attn_k_norm")), matrix(name("attn_gate")), cWidth / per, file.tensor(name("attn_k.weight")).rows / per, per,
        )
    val (before, after)       = (gain(name("ln1")), gain(name("attn_post_norm")))
    val (ffnBefore, ffnAfter) = (gain(name("ln2")), gain(name("ffn_post_norm")))
    val (up, gateUp, down)    = (matrix(name("ffn_up")), matrix(name("ffn_gate")), matrix(name("ffn_down")))
    val hidden: Int           = file.tensor(name("ffn_up.weight")).rows

  private val codec = IArray.tabulate(codecLayers)(CodecLayer(_))
  private val attending = codec.map(_.mixer).collect { case a: Mixer.Attention => a }
  private val kernel    = codec.map(_.mixer).collectFirst { case c: Mixer.Convolution => c.kernel }.getOrElse(1)
  private val cHidden   = codec.map(_.hidden).max
  private val positions = Part * Stack

  private val cx     = backend.alloc(positions * Math.max(cWidth, 2 * bins))
  private val ch     = backend.alloc(positions * Math.max(cWidth, 2 * bins))
  private val cq     = backend.alloc(positions * cWidth)
  private val ck     = backend.alloc(positions * cWidth)
  private val cv     = backend.alloc(positions * cWidth)
  private val cGate  = backend.alloc(positions * attending.map(_.heads).maxOption.getOrElse(1))
  private val cThree = backend.alloc(positions * 3 * cWidth)
  private val cWide  = backend.alloc(positions * cHidden)
  private val cGated = backend.alloc(positions * cHidden)
  private val codecCache  = backend.kvCache(MaxFrames * Stack, attending.map(a => a.kvHeads * a.headDim))
  private val codecMemory = backend.memory(convolving.count(identity), MemorySize(0, (kernel - 1) * cWidth))
  private val codecFrequencies = attending.headOption.map(a => frequencies(a.headDim)).getOrElse(Array.empty[Double])

  /** The sound of `frames` (twelve codes each, frame after frame): samples from -1 to 1. */
  def sound(frames: Array[Int]): Array[Float] =
    if frames.isEmpty then Array.empty
    else
      val sounding = Sounding()
      sounding.more(frames, 0) ++ sounding.end()

  /** A piece of speech turned into sound while it is being made: the codec reads frames in
    * order and looks back, so the sound of a frame is there once the frame is. The speaker
    * has one codec: a piece of speech is finished before the next begins.
    */
  def sounding(): scallama.Voice.Sounding = Sounding()

  final class Sounding extends scallama.Voice.Sounding:
    backend.clear(codecMemory)
    private val istft = Unwinding(Transform, Hop)
    // Half of what a frame has beyond its hop is padding of the transform, at either end.
    private val edge = (Transform - Hop) / 2

    /** The samples that `frames` complete, which follow the `before` frames given earlier. */
    def more(frames: Array[Int], before: Int): Array[Float] =
      val n = frames.length / codebooks
      require(before + n <= MaxFrames, s"at most $MaxFrames frames in a piece of speech")
      val made = (0 until n by Part).toArray.flatMap { first =>
        val count = Math.min(Part, n - first)
        val polar = spectrum(frames, first, count, before + first)
        (0 until count * Stack).toArray.flatMap(position => istft.frame(polar, position * 2 * bins, bins))
      }
      if before == 0 then made.drop(edge) else made

    /** The samples left when no more frames come. */
    def end(): Array[Float] = istft.rest().dropRight(edge)

  /** The spectrum of the `count` frames from `first` on, which are frames `at` onwards of
    * their piece of speech: per position (`Stack` to a frame) the logarithm of the magnitude
    * of every frequency, then its phase. The codec looks back over the positions before,
    * which it keeps from the calls before.
    */
  private def spectrum(frames: Array[Int], first: Int, count: Int, at: Int): Array[Float] =
    // A code stands for a few levels; the levels of a frame's codes together are projected.
    val coded = new Array[Float](count * codebooks * level)
    loop(count * codebooks)(i => System.arraycopy(levels, frames(first * codebooks + i) * level, coded, i * level, level))
    backend.write(ch, coded, coded.length)
    backend.matmul(ch, count)(fromCodes -> cx)
    backend.addBias(cx, fromCodesBias, count, cMiddle)
    backend.matmul(cx, count)(enter -> ch)
    backend.addBias(ch, enterBias, count, cWidth)
    // Every frame becomes `Stack` positions.
    val framed = new Array[Float](count * cWidth)
    backend.read(ch, 0, framed)
    val n = count * Stack
    backend.write(cx, Array.tabulate(n * cWidth)(i => framed(i / (Stack * cWidth) * cWidth + i % cWidth)), n * cWidth)

    val span = Span(0, n, at * Stack)
    for layer <- codec do
      backend.rmsNorm(cx, layer.before, n, cWidth, eps, ch)
      layer.mixer match
        case a: Mixer.Attention =>
          backend.matmul(ch, n)(a.q -> cq, a.k -> ck, a.v -> cv, a.gate -> cGate)
          backend.attend(
            cq, ck, cv, cWide, a.slot, Seq(backend.Sequence(codecCache, span, None)), a.heads, a.kvHeads, a.headDim,
            codecFrequencies, RopePairing.SplitHalf, Some(a.qNorm), Some(a.kNorm), None, eps, (1.0 / Math.sqrt(a.headDim)).toFloat, Window,
          )
          backend.gateBy(cWide, cGate, n * a.heads, a.headDim)
          backend.matmul(cWide, n)(a.out -> ch)
        case Mixer.Convolution(slot, in, taps, kernel, out) =>
          backend.matmul(ch, n)(in -> cThree)
          backend.shortConv(cThree, Seq(backend.Continued(codecMemory, span)), slot, taps, cWidth, kernel, cWide)
          backend.matmul(cWide, n)(out -> ch)
      backend.residual(cx, ch, n, cWidth, Some(layer.after), eps)
      backend.rmsNorm(cx, layer.ffnBefore, n, cWidth, eps, ch)
      backend.matmul(ch, n)(layer.up -> cWide, layer.gateUp -> cGated)
      backend.gated(cGated, cWide, n * layer.hidden, Activation.Silu)
      backend.matmul(cGated, n)(layer.down -> ch)
      backend.residual(cx, ch, n, cWidth, Some(layer.ffnAfter), eps)

    backend.rmsNorm(cx, codecNorm, n, cWidth, eps, cx)
    backend.matmul(cx, n)(leave -> ch)
    backend.addBias(ch, leaveBias, n, 2 * bins)
    val out = new Array[Float](n * 2 * bins)
    backend.read(ch, 0, out)
    out

/** Turns the frames of a spectrum back into sound, frame after frame: each frame is
  * transformed back, weighed by a Hann window and added to its neighbours where they overlap,
  * over the sum of the squared windows there.
  */
private[scallama] final class Unwinding(size: Int, hop: Int):
  private val fourier = Fourier(size)
  private val window  = Spectrogram.hann(size, size)
  private val sums    = new Array[Double](size)
  private val weights = new Array[Double](size)

  /** The `hop` samples that the frame at `at` of `spectrum` completes: for each of `bins`
    * frequencies it has the logarithm of the magnitude, then, after all of those, the phases.
    */
  def frame(spectrum: Array[Float], at: Int, bins: Int): Array[Float] =
    val half = new Array[Float](2 * bins)
    loop(bins) { j =>
      val magnitude = Math.exp(spectrum(at + j))
      half(2 * j) = (magnitude * Math.cos(spectrum(at + bins + j))).toFloat
      half(2 * j + 1) = (magnitude * Math.sin(spectrum(at + bins + j))).toFloat
    }
    val wave = fourier.inverseReal(half)
    loop(size) { j =>
      sums(j) += wave(j) * window(j)
      weights(j) += window(j).toDouble * window(j)
    }
    taken(hop)

  /** What is left when no more frames come. */
  def rest(): Array[Float] = taken(size - hop)

  /** The first `count` samples, which no later frame adds to. */
  private def taken(count: Int): Array[Float] =
    val out = Array.tabulate(count)(i => (if weights(i) > 1e-8 then sums(i) / weights(i) else sums(i)).toFloat)
    System.arraycopy(sums, count, sums, 0, size - count)
    System.arraycopy(weights, count, weights, 0, size - count)
    java.util.Arrays.fill(sums, size - count, size, 0.0)
    java.util.Arrays.fill(weights, size - count, size, 0.0)
    out
