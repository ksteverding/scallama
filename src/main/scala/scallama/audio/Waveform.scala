package scallama.audio

import scallama.{loop, MediaLimits, Preparation, sumOf}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets.ISO_8859_1

/** Sound as samples between -1 and 1. */
object Waveform:
  /** The reason a WAV file could not be decoded. `TooLong` is a refusal by the budget: the file
    * is a WAV file, and handing it to another decoder would only repeat what was refused.
    */
  enum Problem(val message: String):
    case Invalid(why: String) extends Problem(why)
    case TooLong(why: String) extends Problem(why)

  /** A chunk of a RIFF file: its four-letter tag, where its content starts, and its size. */
  private final case class Chunk(tag: String, start: Int, size: Int)

  private enum Encoding(val code: Int):
    case Pcm extends Encoding(1)
    case FloatingPoint extends Encoding(3)

  /** Keep the original code so a refusal can name an unknown encoding. */
  private final case class Format(kind: Int, channels: Int, rate: Int, bits: Int):
    def encoding: Option[Encoding] = Encoding.values.find(_.code == kind)

  /** A WAV header: the sample format and where the sound data begins and how much there is. */
  private final case class Header(format: Format, data: Chunk)

  private def tag(file: Array[Byte], at: Int): String = if at + 4 <= file.length then new String(file, at, 4, ISO_8859_1) else ""

  private def littleEndian(file: Array[Byte]): ByteBuffer = ByteBuffer.wrap(file).order(ByteOrder.LITTLE_ENDIAN)

  private def isWav(file: Array[Byte]): Boolean = tag(file, 0) == "RIFF" && tag(file, 8) == "WAVE"

  /** The chunks after the header. Each has a tag, a size and that many bytes, padded to an even length. */
  private def chunks(file: Array[Byte]): Iterator[Chunk] =
    val in = littleEndian(file)
    Iterator.unfold(12) { at =>
      Option.when(at.toLong + 8 <= file.length) {
        // A chunk may declare more bytes than the file holds (the header of a stream declares
        // the largest size there is). It then has what is there, and the iteration ends with it.
        val held = Math.min(in.getInt(at + 4) & 0x7fffffff, file.length - at - 8)
        (Chunk(tag(file, at), at + 8, held), at + 8 + held + (held & 1))
      }
    }

  private def format(file: Array[Byte], chunk: Chunk): Format =
    val in   = littleEndian(file)
    val kind = in.getShort(chunk.start) & 0xffff
    Format(
      // The extensible format names the real one in the first two bytes of its extension.
      kind = if kind == 0xfffe && chunk.size >= 26 then in.getShort(chunk.start + 24) & 0xffff else kind,
      channels = in.getShort(chunk.start + 2) & 0xffff,
      rate = in.getInt(chunk.start + 4),
      bits = in.getShort(chunk.start + 14) & 0xffff,
    )

  private def header(file: Array[Byte]): Either[Problem, Header] =
    for
      _    <- Either.cond(isWav(file), (), Problem.Invalid("not a WAV file (other audio formats are not supported)"))
      fmt  <- chunks(file).find(c => c.tag == "fmt " && c.size >= 16).map(format(file, _)).toRight(Problem.Invalid("the WAV file does not describe its samples"))
      _    <- Either.cond(fmt.channels >= 1 && fmt.rate >= 1, (), Problem.Invalid("the WAV file does not state its channels and rate"))
      data <- chunks(file).find(_.tag == "data").toRight(Problem.Invalid("the WAV file has no sound data"))
    yield Header(fmt, data)

  /** How one sample is read at a byte offset. */
  private def reader(file: Array[Byte], f: Format): Either[Problem, Int => Float] =
    val in = littleEndian(file)
    import Encoding.*
    (f.encoding, f.bits) match
      case (Some(Pcm), 8)            => Right(i => ((file(i) & 0xff) - 128) / 128f)
      case (Some(Pcm), 16)           => Right(i => in.getShort(i) / 32768f)
      case (Some(Pcm), 24)           => Right(i => ((file(i) & 0xff) | (file(i + 1) & 0xff) << 8 | file(i + 2) << 16) / 8388608f)
      case (Some(Pcm), 32)           => Right(i => in.getInt(i) / 2147483648f)
      case (Some(FloatingPoint), 32) => Right(i => in.getFloat(i))
      case (Some(FloatingPoint), 64) => Right(i => in.getDouble(i).toFloat)
      case _                         => Left(Problem.Invalid(s"unsupported WAV sample format (type ${f.kind}, ${f.bits} bits)"))

  /** Bounds the reads of source samples as well as the decoded samples. Each filter tap mixes
    * all input channels. A low output rate alone cannot bound that work.
    */
  private def work(format: Format, rate: Int, output: Long): Long =
    val taps = if format.rate == rate then 1.0 else 1 + 2 * Lobes * (format.rate.toDouble / rate).max(1)
    Math.ceil(output * taps * format.channels).toLong

  private final case class Measured(format: Format, start: Int, sample: Int => Float, width: Int, frames: Int, output: Long):
    def exceeds(rate: Int, budget: Long): Problem = Problem.TooLong(tooLong(frames, format.rate, rate, output, budget))

    // One channel: the mean of all input channels, read as the resampler asks for it.
    def mono(frame: Int): Float =
      val channels = format.channels
      (sumOf(channels)(c => sample(start + (frame * channels + c) * width)) / channels).toFloat

  private def measure(file: Array[Byte], rate: Int, longest: Option[Int]): Either[Problem, Measured] =
    for
      head   <- header(file)
      sample <- reader(file, head.format)
    yield
      val width  = head.format.bits / 8
      val frames = head.data.size / (width * head.format.channels)
      val output = outputLength(frames, head.format.rate, rate, longest)
      Measured(head.format, head.data.start, sample, width, frames, output)

  /** The number of samples that `decode` would produce from a WAV file at `rate`, from its
    * header alone; None if the bytes are not a WAV file. A prompt checks this before it decodes
    * anything.
    */
  def length(file: Array[Byte], rate: Int, budget: Long = MediaLimits.AudioSamples, longest: Option[Int] = None): Option[Either[Problem, Long]] =
    Option.when(isWav(file)) {
      for
        sound <- measure(file, rate, longest)
        _     <- Either.cond(sound.output <= budget, (), sound.exceeds(rate, budget))
        _     <- Either.cond(work(sound.format, rate, sound.output) <= MediaLimits.AudioSourceVisits, (),
                   Problem.TooLong("WAV resampling exceeds the source decode work limit"))
      yield sound.output
    }

  /** Decodes a WAV file (integer or float samples, any number of channels and any rate) to one
    * channel at `rate` samples per second, or returns the reason it could not. More than
    * `budget` output samples are refused before any sample is allocated. When the model hears
    * only the first `longest` samples, that prefix must fit the budget. The source is read from
    * the file one sample at a time, not held as an array of floats as well.
    */
  def decode(file: Array[Byte], rate: Int, budget: Long = MediaLimits.AudioSamples, longest: Option[Int] = None): Either[Problem, Array[Float]] =
    for
      sound <- measure(file, rate, longest)
      _     <- Either.cond(sound.output <= budget && sound.output <= Int.MaxValue, (), sound.exceeds(rate, budget))
      _     <- Preparation.work(Preparation.Work.Wave, work(sound.format, rate, sound.output)).left.map(Problem.TooLong(_))
      _     <- Preparation.reserveSound(sound.output).left.map(Problem.TooLong(_))
    yield resample(sound.mono, sound.frames, sound.format.rate, rate, sound.output.toInt)

  /** A one-channel WAV file of `samples` (from -1 to 1) at `rate` per second, as 16-bit integers. */
  def encode(samples: Array[Float], rate: Int): Array[Byte] = header(rate, Some(samples.length)) ++ pcm(samples)

  /** The beginning of such a file, before its samples. A file that is sent while it is being
    * made does not know how many samples it will have, and says so with the largest size there
    * is.
    */
  def header(rate: Int, samples: Option[Int]): Array[Byte] =
    val bytes = samples.map(2 * _)
    val out   = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    out.put("RIFF".getBytes(ISO_8859_1)).putInt(bytes.fold(-1)(36 + _)).put("WAVEfmt ".getBytes(ISO_8859_1)).putInt(16)
    out.putShort(Encoding.Pcm.code.toShort).putShort(1).putInt(rate).putInt(2 * rate).putShort(2).putShort(16)
    out.put("data".getBytes(ISO_8859_1)).putInt(bytes.getOrElse(-1))
    out.array()

  /** `samples` (from -1 to 1) as 16-bit integers, the low byte first. */
  def pcm(samples: Array[Float]): Array[Byte] =
    val out = ByteBuffer.allocate(2 * samples.length).order(ByteOrder.LITTLE_ENDIAN)
    samples.foreach(s => out.putShort(Math.round(Math.clamp(s, -1f, 1f) * 32767f).toShort))
    out.array()

  /** The number of samples that `resample` will produce from `frames` at `from` per second
    * when asked for `to`: the length of its output, known before that is allocated.
    */
  private def outputLength(frames: Int, from: Int, to: Int, longest: Option[Int] = None): Long =
    val full = if frames == 0 then 0L else Math.max(1L, Math.round(frames.toDouble * to / from))
    longest.fold(full)(limit => full.min(limit.toLong))

  private def tooLong(frames: Int, from: Int, to: Int, output: Long, budget: Long): String =
    s"decoding from $frames samples at $from per second would produce $output samples at $to per second, more than the limit of $budget decoded samples"

  /** Half-width of the resampling filter in zero crossings. */
  private val Lobes = 16

  /** The same sound at another rate. Every output sample is a sum of the input samples around
    * it, weighted by a windowed sinc that passes only what both rates can represent.
    */
  def resample(samples: Array[Float], from: Int, to: Int): Array[Float] =
    if from == to || samples.isEmpty then samples
    else resample((i: Int) => samples(i), samples.length, from, to, outputLength(samples.length, from, to).toInt)

  /** The same rate change, reading the source from `source` one sample at a time. The samples
    * of a WAV file are never all held as floats, and the work is done one output sample at a
    * time.
    */
  private def resample(source: Int => Float, length: Int, from: Int, to: Int, output: Int): Array[Float] =
    if length == 0 || output == 0 then new Array[Float](0)
    else if from == to then Array.tabulate(output)(source)
    else
      val step   = from.toDouble / to
      val cutoff = Math.min(1.0, to.toDouble / from) // relative to the input's own limit
      val reach  = Lobes / cutoff
      /** The filter at a distance of `x` zero crossings: a sinc multiplied by a raised cosine. */
      def weight(x: Double): Double =
        val sinc = if x == 0.0 then 1.0 else Math.sin(Math.PI * x) / (Math.PI * x)
        sinc * (0.5 + 0.5 * Math.cos(Math.PI * x / Lobes))
      val out = new Array[Float](output)
      loop(output) { o =>
        val center = o * step
        val first  = Math.max(0, Math.ceil(center - reach).toInt)
        val count  = Math.min(length - 1, Math.floor(center + reach).toInt) - first + 1
        val norm   = sumOf(count)(i => weight((first + i - center) * cutoff))
        val value  = sumOf(count)(i => source(first + i) * weight((first + i - center) * cutoff))
        out(o) = (if norm != 0.0 then value / norm else 0.0).toFloat
      }
      out
