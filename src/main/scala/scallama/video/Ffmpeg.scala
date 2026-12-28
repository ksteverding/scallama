package scallama.video

import scallama.{MediaLimits, WorkScope}
import scallama.tokenizer.Stretch
import scallama.vision.{Image, Size}
import java.io.InputStream
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path}
import java.time.Duration
import java.util.concurrent.{ExecutionException, FutureTask, TimeUnit, TimeoutException}
import java.util.concurrent.atomic.AtomicBoolean
import scala.annotation.tailrec
import scala.jdk.CollectionConverters.*
import scala.util.Try

/** What a video file says of its pictures.
  *
  * @param rate   frames per second
  * @param frames how many frames there are
  * @param start  when the first frame is shown, in seconds from the beginning of the file
  */
final case class VideoInfo(size: Size, rate: Double, frames: Int, start: Double):
  def seconds: Double = frames / rate

/** The programs `ffmpeg` and `ffprobe` read video and compressed sound, as llama.cpp reads
  * them. The engine looks for them in the directory named by `SCALLAMA_FFMPEG_DIR`, or else
  * wherever the system finds programs.
  */
object Ffmpeg:
  private[scallama] def program(name: String): String = sys.env.get("SCALLAMA_FFMPEG_DIR").fold(name)(Path.of(_, name).toString)

  /** What the programs are to this engine: ready, absent, or a build without the protocol. */
  enum Status:
    case Ready
    case Missing
    case TooOld(found: String)
    case NoDescriptor(found: String)

  /** The first release with the seekable `fd:` protocol. That protocol reads the uploaded file
    * through a descriptor and opens no path of its own. Older releases are refused by name.
    */
  private val FirstVersion = 6

  /** Whether both programs can be started here and have the `fd` protocol this engine reads with. */
  lazy val available: Boolean = status == Status.Ready

  /** What is said at the start of a media-capable server about a build that cannot be used. */
  def notice: Option[String] = status match
    case Status.TooOld(found) =>
      Some(s"ffmpeg and ffprobe must be version $FirstVersion.0 or newer, the first with the seekable fd protocol: found $found. Video and compressed sound are unavailable until they are upgraded.")
    case Status.NoDescriptor(found) =>
      Some(s"ffmpeg and ffprobe need the seekable fd protocol, which this build does not list ($found). Video and compressed sound are unavailable.")
    case _ => None

  lazy val status: Status =
    (versionOf("ffmpeg"), versionOf("ffprobe")) match
      case (Some(first), Some(second)) =>
        val found = s"${firstLine(first)}; ${firstLine(second)}"
        if Seq(first, second).flatMap(major).exists(_ < FirstVersion) then Status.TooOld(found)
        else if Seq("ffmpeg", "ffprobe").forall(name => protocolsOf(name).exists(_.linesIterator.map(_.trim).contains("fd"))) then Status.Ready
        else Status.NoDescriptor(found)
      case _ => Status.Missing

  private def versionOf(name: String): Option[String] =
    run(Seq(program(name), "-version"), VersionLimit)(out => Right(new String(out.readAllBytes()))).toOption

  private def protocolsOf(name: String): Option[String] =
    run(Seq(program(name), "-hide_banner", "-protocols"), VersionLimit)(out => Right(new String(out.readAllBytes()))).toOption

  private def firstLine(output: String): String = output.linesIterator.nextOption().getOrElse(output.trim)

  /** The major version of a program, read from its `-version` line where that line names one.
    * A release build says `version 6.1`; a snapshot says `version N-...`.
    */
  private[scallama] def major(version: String): Option[Int] =
    """\bversion\s+n?(\d+)\.(\d+)""".r.findFirstMatchIn(version).flatMap(found => found.group(1).toIntOption)

  /** Frames a segment of a video may fall short of what its length promises. */
  private val EndSlack = 2

  private val Missing = "video and compressed sound need the programs ffmpeg and ffprobe (on the PATH, or in SCALLAMA_FFMPEG_DIR)"

  /** A reader may deliberately stop after a prefix. Only a read through EOF needs the exit status. */
  private final class Output(pipe: InputStream) extends InputStream:
    val eof = new AtomicBoolean()
    private def observed(n: Int): Int =
      if n < 0 then eof.set(true)
      n
    override def read(): Int = observed(pipe.read())
    override def read(bytes: Array[Byte], from: Int, length: Int): Int = observed(pipe.read(bytes, from, length))
    override def close(): Unit = pipe.close()

  /** Drain stderr at the same time as stdout so a diagnostic can never fill the pipe. Keep its last 4 KiB. */
  private def errorTail(pipe: InputStream): String =
    val size = 4096
    @tailrec def drain(previous: Array[Byte]): String =
      val next = pipe.readNBytes(size)
      if next.length == size then drain(next)
      else String(previous.takeRight(size - next.length) ++ next, java.nio.charset.StandardCharsets.UTF_8).trim
    drain(Array.emptyByteArray)

  /** Runs a program and hands its output to `read`. It returns an error if the program cannot
    * be started, if the program fails without `read` having found what it wanted, or if the
    * program does not finish within `limit`, in which case the program is stopped.
    */
  private[scallama] def run[A](command: Seq[String], limit: Duration, input: Option[Path] = None)(read: InputStream => Either[String, A]): Either[String, A] =
    WorkScope.check()
    val scope = WorkScope.current
    val stdin = input.fold(ProcessBuilder.Redirect.from(java.io.File("/dev/null")))(file => ProcessBuilder.Redirect.from(file.toFile))
    Try(ProcessBuilder(command.asJava).redirectInput(stdin).start()).toEither.left
      .map(_ => Missing)
      .flatMap { process =>
        // Reading a program's output blocks until the program closes it. A program that never
        // finishes would hold the caller forever, so the reading runs in parallel and is given up on.
        val errors = new FutureTask[String](() => errorTail(process.getErrorStream))
        val diagnostics = Thread.ofPlatform().daemon(true).name("scallama-ffmpeg-stderr").start(errors)
        val answer = new FutureTask[Either[String, A]](() =>
          val output = new Output(process.getInputStream)
          read(output).flatMap { value =>
            if !output.eof.get() then Right(value)
            else if !process.waitFor(1, TimeUnit.SECONDS) then Left(s"${named(command)} closed its output but did not exit within one second")
            else
              val status = process.exitValue()
              Either.cond(status == 0, value, {
                val detail = Try(errors.get(1, TimeUnit.SECONDS)).getOrElse("")
                s"${named(command)} exited with status $status $detail".trim
              })
          }
        )
        val interrupted = new AtomicBoolean(false)
        val reader = Thread.ofPlatform().daemon(true).name("scallama-ffmpeg").start(answer)
        // The child process and everything it started are stopped forcibly on every path: on a
        // timeout, an interruption, a failed read, or a read that already has what it needs while
        // the child still writes. Closing the pipe lets a reader that is blocked on it finish.
        def stop(): Unit =
          val end = System.nanoTime() + WorkScope.GraceNanos
          def left = (end - System.nanoTime()).max(0L).min(scope.fold(Long.MaxValue)(_.graceRemaining))
          Try(process.descendants().forEach(p => p.destroyForcibly(): Unit)): Unit
          process.destroyForcibly()
          Try(process.getInputStream.close()): Unit
          Try(process.waitFor(left, TimeUnit.NANOSECONDS)): Unit
          Try(reader.join(Duration.ofNanos(left))): Unit
          Try(diagnostics.join(Duration.ofNanos(left))): Unit
        try
          try answer.get(scope.fold(limit.toNanos)(s => limit.toNanos.min(s.remaining)), TimeUnit.NANOSECONDS)
          catch
            case e: ExecutionException =>
              Left(s"${named(command)} failed: ${scallama.Messages.text(e.getCause)}")
            case _: TimeoutException =>
              WorkScope.check()
              Left(s"${named(command)} did not finish within ${limit.toSeconds} s; it may be waiting, or the file may be damaged or too large (SCALLAMA_FFMPEG_TIMEOUT sets the bound in seconds)")
            case _: InterruptedException =>
              interrupted.set(true)
              Left(s"${named(command)} was interrupted while it ran")
        finally
          stop()
          if interrupted.get then Thread.currentThread().interrupt()
      }

  /** The name of a program, without the directory it is in, for an error to a person. */
  private def named(command: Seq[String]): String = Path.of(command.head).getFileName.toString

  /** The longest time a program may run on `file`: a minute plus one second for each MiB of the
    * file, up to half an hour. `SCALLAMA_FFMPEG_TIMEOUT` sets the bound in seconds instead.
    */
  private def limitFor(file: Path): Duration =
    sys.env.get("SCALLAMA_FFMPEG_TIMEOUT").flatMap(_.toLongOption).filter(_ > 0).map(seconds => Duration.ofSeconds(seconds))
      .getOrElse(bound(Try(Files.size(file)).getOrElse(0L)))

  /** The default time limit for a program on a file of `bytes`: a minute plus one second for
    * each MiB of the file, up to half an hour.
    */
  private[scallama] def bound(bytes: Long): Duration =
    Duration.ofSeconds(Math.min(MostSeconds, DefaultSeconds + Math.max(0L, bytes) / MiB))

  private val VersionLimit   = Duration.ofSeconds(10)
  private val DefaultSeconds = 60L
  private val MostSeconds    = 1800L
  private val MiB            = 1024L * 1024L

  /** The demuxers an uploaded file may be read as: the self-contained containers this engine
    * takes. A playlist or concat script names another file or address, which neither list
    * allows, and `fd` opens no other descriptor.
    */
  private val Formats      = "mov,matroska,avi,mpegts,wav,mp3,flac,ogg,aac,aiff"
  private val InputOptions = Seq("-protocol_whitelist", "fd", "-format_whitelist", Formats, "-i", "fd:")
  private val PcmChunk     = 64 * 1024
  /** The number of decoder threads for frames. Each thread holds its own reference frames.
    * Without a bound, ffmpeg starts one thread per core. On 12 cores that took a 4K/60 clip from
    * 300 to 630 MB at the same speed.
    */
  private val DecoderThreads = Seq("-threads", "4")

  /** A time in seconds with six decimals, as ffmpeg's own options take it. */
  private def seconds(value: Double): String = "%.6f".formatLocal(java.util.Locale.ROOT, value)

  /** Gives `use` the content of a file as a file on disk, which is what the programs read. */
  def withFile[A](content: Array[Byte])(use: Path => A): A =
    val file = Files.createTempFile("scallama-media", ".bin")
    try
      Files.write(file, content)
      use(file)
    finally Files.deleteIfExists(file): Unit

  /** What `file` says of its first stream of pictures, or why it is not a video. */
  def probe(file: Path): Either[String, VideoInfo] =
    notice.toLeft(()).flatMap(_ => probeReady(file))

  private def probeReady(file: Path): Either[String, VideoInfo] =
    val command = Seq(
      // Not every kind of file says how many frames it has, so they are counted as well.
      program("ffprobe"), "-v", "quiet", "-count_packets", "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_packets,start_time",
      "-select_streams", "v:0", "-of", "default=noprint_wrappers=1",
    ) ++ InputOptions
    run(command, limitFor(file), Some(file))(out => videoInfo(String(out.readAllBytes()).linesIterator))

  /** A video as ffprobe's `key=value` lines describe it. The average rate is tried before
    * `r_frame_rate`, which ffprobe guesses from timestamps. For an MKV written by FFmpeg 6.0 it
    * guessed 500 or 1000 frames a second where there were two, and the length came out wrong.
    */
  private[video] def videoInfo(lines: Iterator[String]): Either[String, VideoInfo] =
    val said = lines.flatMap(_.split("=", 2) match
      case Array(key, value) => Some(key -> value.trim)
      case _                 => None
    ).toMap
    def number(key: String): Option[Double] = said.get(key).flatMap(_.toDoubleOption)
    // A rate is written as a fraction; 0/0 where it is not known.
    def rate(key: String) = said.get(key).flatMap(_.split("/") match
      case Array(n, d) => for a <- n.toDoubleOption; b <- d.toDoubleOption if b > 0 && a > 0 yield a / b
      case Array(n)    => n.toDoubleOption.filter(_ > 0)
      case _           => None
    )
    val frames = number("nb_frames").orElse(number("nb_read_packets")).map(_.toInt).filter(_ > 0)
    (for width <- number("width"); height <- number("height"); perSecond <- rate("avg_frame_rate").orElse(rate("r_frame_rate")); count <- frames
       if width > 0 && height > 0
    yield VideoInfo(Size(width.toInt, height.toInt), perSecond, count, number("start_time").getOrElse(0.0)))
      .toRight("not a video this engine can read")

  /** Frames of a video as images of `size`. With `wanted`, it returns those frames of the file,
    * by their number (ascending; a number may repeat). Without `wanted`, it returns as many as
    * `perSecond` asks for. With `part`, the video is that segment of the file, and its first
    * frame has number 0. No more than `budget` bytes of frames are held; a video that would
    * give more is refused.
    */
  def frames(file: Path, size: Size, scaled: Boolean, wanted: Option[Seq[Int]], perSecond: Double, part: Option[Stretch] = None, budget: Long = scallama.MediaLimits.VideoFrameBytes): Either[String, IndexedSeq[Image]] =
    notice.toLeft(()).flatMap(_ => framesReady(file, size, scaled, wanted, perSecond, part, budget))

  private def framesReady(file: Path, size: Size, scaled: Boolean, wanted: Option[Seq[Int]], perSecond: Double, part: Option[Stretch], budget: Long): Either[String, IndexedSeq[Image]] =
    // The filter llama.cpp resizes frames with, so that both see the same pictures.
    val scale  = s"scale=${size.width}:${size.height}:flags=bicubic+accurate_rnd+full_chroma_int:param0=0:param1=0.5"
    val resized = if scaled then Some(s"format=rgb24,$scale") else None
    val filter = wanted match
      case Some(_) => resized
      case None    => Some(Seq(Some("fps=%.6f".formatLocal(java.util.Locale.ROOT, perSecond)), resized).flatten.mkString(","))
    val stretch = part.toSeq.flatMap(p => Seq("-ss", seconds(p.from), "-t", seconds(p.seconds)))
    val command = Seq(program("ffmpeg"), "-nostdin") ++ stretch ++ DecoderThreads ++ InputOptions ++ filter.toSeq.flatMap(Seq("-vf", _)) ++
      wanted.toSeq.flatMap(numbers => Seq("-frames:v", (numbers.last + 1).toString)) ++ Seq("-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1", "-loglevel", "error")
    val area = size.area
    if size.width <= 0 || size.height <= 0 || area > Int.MaxValue / 3 || 3 * area > budget then
      Left(s"video frame dimensions exceed the limit of $budget frame bytes")
    else run(command, limitFor(file), Some(file))(readFrames(_, size, wanted, budget))

  /** One scratch frame drains the pipe. Only selected frames are copied, and the byte check
    * runs before every allocation that is kept, including the first.
    */
  private[scallama] def readFrames(out: InputStream, size: Size, wanted: Option[Seq[Int]], budget: Long): Either[String, IndexedSeq[Image]] =
    val bytes = size.area * 3
    if size.width <= 0 || size.height <= 0 || size.area > Int.MaxValue / 3 || bytes > budget then Left("frame exceeds raw frame byte limit")
    else
      val scratch = new Array[Byte](bytes.toInt)
      val frames = Vector.newBuilder[Image]
      val selected = wanted.map(_.groupMapReduce(identity)(_ => 1)(_ + _))
      @tailrec def read(index: Int, held: Long, count: Int): Either[String, IndexedSeq[Image]] =
        if out.readNBytes(scratch, 0, scratch.length) < scratch.length then
          val found = frames.result()
          val short = wanted.fold(0)(_.length - count)
          Either.cond(found.nonEmpty && short >= 0 && short <= EndSlack,
            found ++ Vector.fill(short)(found.last), "the frames of the video could not be read")
        else
          val copies = selected.fold(1)(_.getOrElse(index, 0))
          if copies == 0 then read(index + 1, held, count)
          else if bytes > budget - held then Left(s"video exceeds the limit of $budget raw frame bytes")
          else
            val image = Image(size.width, size.height, scratch.clone())
            frames ++= Vector.fill(copies)(image)
            read(index + 1, held + bytes, count + copies)
      read(0, bytes, 0)

  /** PCM samples from `input` (32-bit floats, low byte first) as one channel. No more than
    * `budget` samples are accepted; the reading stops as soon as one more would exceed the budget.
    */
  private[scallama] def pcm(input: InputStream, rate: Int, budget: Long, reserve: (Long, Long) => Either[String, Unit] = (_, _) => Right(())): Either[String, Array[Float]] =
    val held   = new Collected
    val chunk = (budget.min(PcmChunk / 4) * 4 + 1).min(PcmChunk).toInt
    lazy val buffer = new Array[Byte](chunk)
    val most   = if budget > Long.MaxValue / 4 then Long.MaxValue else budget * 4
    @tailrec def drain(total: Long): Either[String, Long] =
      val read = input.read(buffer)
      if read < 0 then Right(total)
      else if total + read > most then Left(tooMany(rate, budget, (total + read) / 4))
      else
        val samples = (total + read) / 4 - total / 4
        reserve(4L * read, samples) match
          case Left(error) => Left(error)
          case Right(_) =>
            held.write(buffer, 0, read)
            drain(total + read)
    reserve(chunk, 0L).flatMap(_ => drain(0)).map { total =>
      val samples = new Array[Float]((total / 4).toInt)
      ByteBuffer.wrap(held.held, 0, total.toInt).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(samples)
      samples
    }

  private def tooMany(rate: Int, budget: Long, read: Long): String =
    s"the sound is longer than the limit of $budget decoded samples at $rate per second: $read samples were read before it was stopped"

  /** Why a file's sound could not be read: it has none, or it was refused with a reason. */
  enum SoundFailure(val message: String):
    case Absent extends SoundFailure("no sound could be read from the file")
    case Refused(why: String) extends SoundFailure(why)

  /** The first stream of sound in a file (a video, or sound in any format) as one channel at
    * `rate` samples per second. With `part`, only that segment of the file is decoded. A model
    * that hears a prefix takes at most `longest` samples at the output rate.
    */
  def sound(file: Path, rate: Int, part: Option[Stretch] = None, budget: Long = MediaLimits.AudioSamples, longest: Option[Int] = None): Either[SoundFailure, Array[Float]] =
    notice.toLeft(()).flatMap(_ => hasSound(file)).left.map(SoundFailure.Refused(_)).flatMap {
      case true  => soundReady(file, rate, part, budget, longest)
      case false => Left(SoundFailure.Absent)
    }

  private def hasSound(file: Path): Either[String, Boolean] =
    val command = Seq(program("ffprobe"), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "csv=p=0") ++ InputOptions
    run(command, limitFor(file), Some(file))(out => Right(String(out.readAllBytes()).trim.nonEmpty))

  private def readSound[A](file: Path, rate: Int, part: Option[Stretch], longest: Option[Int] = None)(read: InputStream => Either[String, A]): Either[String, A] =
    val stretch = part.toSeq.flatMap(p => Seq("-ss", seconds(p.from), "-t", seconds(p.seconds)))
    // After the input seek, timestamps are relative to the segment. Keep the silence before its
    // first audio packet and cap the resampled output at the end of the segment.
    val filter = if part.isEmpty && longest.isEmpty then Seq.empty else
      val resample = if part.nonEmpty then s"aresample=$rate:first_pts=0" else s"aresample=$rate"
      Seq("-af", longest.fold(resample)(samples => s"$resample,atrim=end_sample=$samples"))
    val duration = part.toSeq.flatMap(p => Seq("-t", seconds(p.seconds)))
    val command = Seq(program("ffmpeg"), "-nostdin") ++ stretch ++ InputOptions ++
      Seq("-map", "0:a:0", "-vn", "-ac", "1", "-ar", rate.toString) ++ filter ++ duration ++ Seq("-f", "f32le", "pipe:1", "-loglevel", "error")
    run(command, limitFor(file), Some(file))(read)

  /** A short or absent track can fit even when a full-length track would exceed the request.
    * In that case, count the PCM of the actual seeks without keeping it.
    */
  private[video] def checkSoundPlan(file: Path, rate: Int, parts: Seq[Stretch], budget: Long): Either[String, Unit] =
    if parts.iterator.map(p => Math.ceil(p.seconds * rate) + 1).sum <= budget then Right(())
    else hasSound(file).flatMap {
      case false => Right(())
      case true =>
        parts.foldLeft[Either[String, Long]](Right(budget)) { (remaining, part) =>
          remaining.flatMap { left =>
            readSound(file, rate, Some(part)) { out =>
              val samples = out.transferTo(java.io.OutputStream.nullOutputStream()) / 4
              Either.cond(samples <= left, left - samples, s"video parts exceed the remaining limit of $budget decoded samples")
            }
          }
        }.map(_ => ())
    }

  private def soundReady(file: Path, rate: Int, part: Option[Stretch], budget: Long, longest: Option[Int]): Either[SoundFailure, Array[Float]] =
    val claim = scallama.Preparation.current
    val reading = new java.util.concurrent.atomic.AtomicBoolean(true)
    // The pipe reader borrows the request's allowance while the request thread waits.
    // After a timeout, a reader that is unwinding cannot reclaim the memory of a retired
    // subrequest.
    def reserve(memory: Long, samples: Long): Either[String, Unit] = reading.synchronized {
      if reading.get() then claim.fold[Either[String, Unit]](Right(()))(_.charge(memory, sound = samples))
      else Left("the audio reader has closed")
    }
    try readSound(file, rate, part, longest)(out => pcm(out, rate, budget, reserve))
      .left.map(SoundFailure.Refused(_))
      .flatMap(samples => Either.cond(samples.nonEmpty, samples, SoundFailure.Absent))
    finally reading.synchronized { reading.set(false) }

  /** Bytes read from a child, without the copy that `toByteArray` would make of them. */
  private final class Collected extends java.io.ByteArrayOutputStream:
    def held: Array[Byte] = buf
