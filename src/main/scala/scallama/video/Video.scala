package scallama.video

import scallama.{MediaLimits, Preparation}
import scallama.audio.{AudioInput, Lfm3Audio, PreparedAudio}
import scallama.tokenizer.Segment
import scallama.vision.{Image, ImageInput, Lfm3Vision, PreparedImage, Size, VideoReading}
import java.math.{BigDecimal, RoundingMode}
import java.nio.file.Path
import java.util.Locale

/** A piece of a video among the inputs of a model, in the order they are given. */
enum VideoPiece:
  case Words(text: String)

  /** A frame, or two that the encoder takes as one image. */
  case Picture(image: PreparedImage)

  /** Rows `first until first + count` of the video's sound. */
  case Sound(audio: PreparedAudio, first: Int, count: Int)

/** Lays a video out for a model as llama.cpp does (MIT License; see NOTICE), following each
  * model's own input processing: frames picked evenly over its length, with the time written
  * in front of them, and for models that hear as well, the sound that goes with the frames.
  */
object Video:
  /** Frames per second for the models that see every frame as an image of its own. */
  val StillsPerSecond = 4.0

  /** How often the time is written between frames, in seconds. */
  val StampEvery = 5.0

  /** Frames per second for the models that see frames in pairs. */
  val PairsPerSecond = 2.0

  /** The most frames a model that hears looks at. */
  private val MostFramesHeard = 384

  /** Positions a picture takes in addition to its rows: its markers and the time written with it. */
  private val Around = 8

  /** The pieces of a video file for a model with the image input `eyes` and, if it has one,
    * the sound input `ears`, or why the file cannot be shown. A video that would take more
    * than `room` positions is shown in smaller frames, and if that is not enough, in fewer
    * frames spread over its whole length. With `part`, only that segment of the video is
    * shown, and the times written with it are those of the whole video.
    */
  def read(content: Array[Byte], eyes: ImageInput, ears: Option[AudioInput], room: Int, part: Option[Segment] = None, frameBudget: Long = MediaLimits.VideoFrameBytes): Either[String, Seq[VideoPiece]] =
    Ffmpeg.withFile(content) { file =>
      Ffmpeg.probe(file).flatMap { whole =>
        val seen = Seen(file, within(whole, part), part, scallama.digest(content))
        if whole.size.area > MediaLimits.ImageSourcePixels then Left("video exceeds the source pixel limit")
        else Preparation.work(Preparation.Work.Video, seen.info.frames.toLong * whole.size.area).flatMap { _ => eyes.video match
          case VideoReading.Stills      => stills(seen, eyes, room, frameBudget)
          case VideoReading.Pairs(most) =>
            val heard = hearing(eyes, ears)
            pairs(seen, eyes, heard, Math.min(most, heard.fold(most)(_ => MostFramesHeard)), room, frameBudget)
        }
      }
    }

  /** Of the models here, LFM3 with both encoders hears the sound that goes with the frames. */
  private def hearing(eyes: ImageInput, ears: Option[AudioInput]): Option[AudioInput] = (eyes, ears) match
    case (_: Lfm3Vision, Some(lfm: Lfm3Audio)) => Some(lfm)
    case _                                     => None

  /** What is shown of a file: all of it, or a segment, which `info` then describes.
    *
    * The exact seek and duration determine what FFmpeg yields at the end, even for two
    * segments that round to the same frame count.
    */
  private final case class Seen(file: Path, info: VideoInfo, part: Option[Segment], digest: String):
    /** When the first frame is shown, counted from the beginning of the whole video. */
    def from: Double = part.fold(0.0)(_.from)

    private val excerpt = part.fold("whole")(p => s"${p.from}+${p.seconds}")
    def named(what: String): String = s"$digest@$excerpt$what"

  /** The video's info for the segment `part` alone. */
  private def within(whole: VideoInfo, part: Option[Segment]): VideoInfo = part.fold(whole) { p =>
    val seconds = Math.max(0.0, Math.min(p.seconds, whole.seconds - p.from))
    whole.copy(frames = Math.max(1, Math.rint(seconds * whole.rate).toInt), start = whole.start + p.from)
  }

  /** The shortest and longest segment, in seconds, that a long video is looked at in. */
  private val ShortestPart = 2
  private val LongestPart  = 120

  /** The segments in which a video can be looked at one after the other. Each segment is
    * shown with its frames at their usual size and rate within `room` positions. There are
    * as few segments as that takes, all of the same length.
    */
  def parts(content: Array[Byte], eyes: ImageInput, ears: Option[AudioInput], room: Int): Either[String, Seq[Segment]] =
    Ffmpeg.withFile(content) { file =>
      for
        info <- Ffmpeg.probe(file)
        plan <- parts(info, eyes, ears, room)
        _ <- (Preparation.current, hearing(eyes, ears)) match
          case (Some(claim), Some(ear)) => Ffmpeg.checkSoundPlan(file, ear.rate, plan, claim.samplesLeft)
          case _                        => Right(())
      yield plan
    }

  /** The segments of a video whose probe is `info`. It refuses a duration that is not
    * finite, or a request that would take more parts than the limit allows.
    */
  private[scallama] def parts(info: VideoInfo, eyes: ImageInput, ears: Option[AudioInput], room: Int): Either[String, Seq[Segment]] =
    if !info.seconds.isFinite then Left("the video's duration is not a finite number of seconds")
    else if info.seconds < 0 then Left("the video's duration is negative")
    else stretches(info, eyes, ears, room)

  private def stretches(info: VideoInfo, eyes: ImageInput, ears: Option[AudioInput], room: Int): Either[String, Seq[Segment]] =
    val heard = hearing(eyes, ears)
    /** Positions a segment of `seconds` takes. */
    def needed(seconds: Int): Double =
      val sound = heard.fold(0)(ears => ears.rows(seconds * ears.rate))
      eyes.video match
        case VideoReading.Stills   => seconds * StillsPerSecond * (eyes.rowsOf(eyes.targetSize(info.size.width, info.size.height)) + Around)
        case VideoReading.Pairs(_) =>
          val frames = Math.max(4, (seconds * PairsPerSecond).toInt)
          (frames + 1) / 2 * (eyes.rowsOf(wholeCells(eyes.frameSize(frames, info.size), eyes)) + Around) + sound
    val longest = (LongestPart to ShortestPart by -1).find(needed(_) <= room).getOrElse(ShortestPart)
    val wanted  = Math.ceil(info.seconds / longest)
    val maximum = Preparation.current.fold(MediaLimits.VideoParts)(_.partsLeft)
    if !wanted.isFinite || wanted > maximum then
      Left(s"the video is ${info.seconds} seconds long and would be looked at in ${wanted.toLong} parts, more than the limit of $maximum parts")
    else
      val count = Math.max(1, wanted.toInt)
      Right((0 until count).map(i => Segment(i * info.seconds / count, info.seconds / count)))

  /** `size` as a whole number of the cells an image is cut into. */
  private def wholeCells(size: Size, eyes: ImageInput): Size =
    Size(Math.max(1, Math.rint(size.width.toDouble / eyes.cell).toInt) * eyes.cell, Math.max(1, Math.rint(size.height.toDouble / eyes.cell).toInt) * eyes.cell)

  /** Each frame uses a raw raster, a possible second raster at the model's dimensions, and
    * horizontal filter scratch. The reader also has one drain buffer.
    */
  private def frameLimit(size: Size, target: Size, budget: Long): Long =
    Preparation.current.fold(budget) { claim =>
      val raw = 3L * size.area
      val per = raw + ImageInput.resizeBytes(size, target)
      val count = if raw <= 0 || per <= 0 then 0L else ((claim.samplingBytes - raw).max(0L) / per).min(claim.pixelRoom / size.area)
      budget.min(raw * (count + 1))
    }

  private def frames(seen: Seen, size: Size, target: Size, wanted: Option[Seq[Int]], rate: Double, budget: Long): Either[String, IndexedSeq[Image]] =
    val cap = frameLimit(size, target, budget)
    def read(limit: Long) = Ffmpeg.frames(seen.file, size, scaled = size != seen.info.size, wanted, rate, seen.part, limit)
    Preparation.current match
      case None => read(cap)
      case Some(claim) =>
        val raw = size.area * 3
        // The plan includes a final frame at the time boundary of an fps filter. The pipe
        // reader enforces this plan even if a container's duration estimate was short.
        val planned = wanted.fold((Math.ceil(seen.info.seconds * rate) + 1).toLong.min((cap / raw - 1).max(0L)))(_.size.toLong)
        val cost = raw + planned * (raw + ImageInput.resizeBytes(size, target))
        claim.charge(cost, picture = planned * size.area).flatMap(_ => read(cap.min(raw * (planned + 1))))

  /** Frames at a steady rate, each a separate image. After the first frame, and then
    * whenever `StampEvery` seconds have passed, the time follows in minutes and seconds.
    */
  private def stills(seen: Seen, eyes: ImageInput, room: Int, frameBudget: Long): Either[String, Seq[VideoPiece]] =
    import seen.info
    // Frames are made smaller before there are fewer of them: as many per second as fit at
    // the smallest size, and no more than the models are used to. The rate is lowered again
    // when the frames it would keep would exceed the byte limit.
    val usual = eyes.targetSize(info.size.width, info.size.height)
    val most  = rowsEach(Math.ceil(info.seconds * StillsPerSecond).toInt, eyes.rowsOf(usual), eyes, room)
    val size  = eyes.within(usual, most)
    val kept  = eyes.within(eyes.targetSize(size.width, size.height), most)
    val each  = eyes.rowsOf(kept)
    val frameBytes = size.area * 3
    val cap = frameLimit(size, kept, frameBudget)
    if frameBytes > cap / 2 then
      Left(s"a frame and its drain buffer need ${frameBytes * 2} bytes, limit $cap frame bytes")
    else
      val byRoom  = Math.max(1, room / (each + Around)).toDouble / info.seconds
      val byBytes = Math.max(1L, cap / (size.area * 3) - 1L).toDouble / info.seconds
      val rate    = Math.min(StillsPerSecond, Math.min(byRoom, byBytes))
      frames(seen, size, kept, None, rate, frameBudget).map { frames =>
        VideoPiece.Words("Video:") +: frames.zipWithIndex.flatMap { (frame, i) =>
          val seconds = seen.from + i / rate
          val stamped = i == 0 || Math.floor(seconds / StampEvery) > Math.floor((seen.from + (i - 1) / rate) / StampEvery)
          // Written with a point whatever the language of the machine.
          val stamp = Option.when(stamped)(VideoPiece.Words("[%dm%.2fs]".formatLocal(Locale.ROOT, (seconds / 60).toInt, seconds - (seconds / 60).toInt * 60)))
          VideoPiece.Picture(eyes.prepared(frame, seen.named(s"/$rate/$most+$i"), most)) +: stamp.toSeq
        }
      }

  /** How many rows each of `pictures` pictures may have so that together they fit `room`
    * positions: the `rows` they have anyway, or fewer, down to the fewest `eyes` makes sense of.
    */
  private def rowsEach(pictures: Int, rows: Int, eyes: ImageInput, room: Int): Int =
    Math.clamp(room.toLong / Math.max(1, pictures) - Around, Math.min(eyes.frameFloor, rows), rows)

  /** The numbers of the frames that are looked at in a video of `count` frames at `rate` per
    * second. There are two per second, at least four and at most `most`, spread evenly from
    * the first frame to the last.
    */
  def picked(count: Int, rate: Double, most: Int): IndexedSeq[Int] =
    val n    = Seq(Math.max(4L, (count / rate * PairsPerSecond).toLong), most.toLong, count.toLong).min.toInt
    val step = if n > 1 then (count - 1).toDouble / (n - 1) else 0.0
    (0 until n).map(i => Math.rint(i * step).toInt)

  /** What is written in front of a pair of frames: a time in seconds to one decimal place,
    * written as C's `printf` writes it.
    */
  def stamp(seconds: Double): String = s"<${BigDecimal(seconds).setScale(1, RoundingMode.HALF_EVEN).toPlainString} seconds>"

  /** For each pair of the frames in `numbers`, the rows of the video's sound that go with
    * it, as the first row and how many rows: the sound from the pair's first frame to the
    * next pair's first frame. A pair's rows end at the row nearest to where its sound ends,
    * and the last pair that has any sound has the rest.
    *
    * @param rate       frames per second of the video
    * @param samples    samples of sound, `perSecond` of them a second
    * @param rowSamples samples a row stands for
    * @param rows       rows of the whole sound
    */
  def soundRows(numbers: IndexedSeq[Int], rate: Double, samples: Int, perSecond: Int, rowSamples: Int, rows: Int): IndexedSeq[(Int, Int)] =
    val groups = (numbers.length + 1) / 2
    val ends   = (1 to groups).map(g => if g == groups then samples else Math.min(samples.toDouble, Math.rint(numbers(2 * g) / rate * perSecond)).toInt)
    def begins(g: Int) = if g == 0 then 0 else ends(g - 1)
    val last   = ends.indices.findLast(g => ends(g) > begins(g)).getOrElse(0)
    ends.indices.scanLeft((0, 0)) { case ((first, count), g) =>
      val dealt = first + count
      val until = if ends(g) <= begins(g) then dealt else if g == last then rows else Math.clamp(Math.rint(ends(g).toDouble / rowSamples).toLong, dealt, rows)
      (dealt, until - dealt)
    }.tail

  /** Frames in pairs. Each pair has the time between its two frames in front of it, and
    * behind it the sound up to the next pair for a model that hears.
    */
  private def pairs(seen: Seen, eyes: ImageInput, ears: Option[AudioInput], most: Int, room: Int, frameBudget: Long): Either[String, Seq[VideoPiece]] =
    import seen.{file, info}
    val sound = ears match
      case Some(ear) => soundtrack(file, info, ear, seen.digest, seen.part)
      case None      => Right(None)
    sound.flatMap { sound =>
      val forFrames = room - sound.fold(0)(_.rows)
      /** The frames when at most `limit` are looked at, their size (smaller than usual if
        * they would not fit otherwise), and the positions they take.
        */
      def chosen(limit: Int) =
        val numbers = picked(info.frames, info.rate, limit)
        val pairs   = (numbers.length + 1) / 2
        val usual   = eyes.frameSize(numbers.length, info.size)
        val whole   = wholeCells(usual, eyes)
        val size    = eyes.within(whole, rowsEach(pairs, eyes.rowsOf(whole), eyes, forFrames))
        (numbers, if size == whole then usual else size, pairs * (eyes.rowsOf(size) + Around))
      // Then fewer frames, a pair at a time, until they fit together with the sound.
      val (numbers, size, _) = Iterator.iterate(chosen(most))((fewer, _, _) => chosen(fewer.length - 2))
        .dropWhile((picked, size, needed) => picked.length > 2 && (needed > forFrames ||
          (picked.length + 1L) * size.area * 3 > frameLimit(size, wholeCells(size, eyes), frameBudget))).next()
      frames(seen, size, wholeCells(size, eyes), Some(numbers), 0.0, frameBudget).map { frames =>
        val pictures = frames.grouped(2).toIndexedSeq.zipWithIndex.map { (pair, g) =>
          val at = 2 * g
          val key = seen.named(s"/$size/${numbers.length}+${numbers(at)},${numbers.lift(at + 1).getOrElse(-1)}")
          VideoPiece.Picture(eyes.paired(pair.head, pair.lift(1), key))
        }
        // A pair's time is midway between its frames; a last frame alone has its own.
        val times = pictures.indices.map(g => seen.from + (numbers(2 * g) + numbers(Math.min(2 * g + 1, numbers.length - 1))) / info.rate / 2)
        val heard = sound.map(audio => soundRows(numbers, info.rate, audio.samples.length, ears.fold(1)(_.rate), ears.fold(1)(_.rowSamples), audio.rows))
        pictures.indices.flatMap { g =>
          val rows = for audio <- sound; (first, count) <- heard.map(_(g)) if count > 0 yield VideoPiece.Sound(audio, first, count)
          Seq(VideoPiece.Words(stamp(times(g))), pictures(g)) ++ rows
        }
      }
    }

  /** The sound of the segment of the file that the frames span, as one recording; none if
    * the file has no sound.
    */
  private[scallama] def soundtrack(file: Path, info: VideoInfo, ears: AudioInput, digest: String, part: Option[Segment] = None, budget: Long = MediaLimits.AudioSamples): Either[String, Option[PreparedAudio]] =
    // An input seek adds the container's start time itself. So the segment is named by its
    // offset in the file, as the frames of a part are, not by the stream's start time.
    val stretch = part.getOrElse(Segment(0.0, info.seconds))
    Ffmpeg.sound(file, ears.rate, Some(stretch), Preparation.soundLimit(budget)) match
      case Right(all) =>
        Right(Option.when(all.length >= ears.shortest)(PreparedAudio(all, ears.rows(all.length), s"$digest+audio/${ears.rate}@${stretch.from}+${stretch.seconds}")))
      case Left(Ffmpeg.SoundFailure.Absent)         => Right(None)
      case Left(Ffmpeg.SoundFailure.Refused(why))   => Left(why)
