package scallama

import scallama.tokenizer.PromptText
import java.util.Base64
import java.util.concurrent.atomic.AtomicBoolean
import scala.util.Try

/** Preparation owns the scratch memory of a request until the request's inputs are ready for the model queue.
  * The FFmpeg PCM reader may add to the request's claim while the request thread waits for it.
  */
private[scallama] final class Preparation(val limits: ServingLimits, upload: Long, reserve: Long => Boolean = _ => true):
  private var bytes = (limits.requestPreparation - upload).max(0L)
  private val contended = new AtomicBoolean()
  def busy: Boolean = contended.get()

  private var pixels = limits.pixels
  private var samples = limits.samples
  private var parts = limits.videoParts
  private var sources = Map.from(Preparation.Work.values.map(w => w -> w.limit(limits)))

  def work(kind: Preparation.Work, visits: Long): Either[String, Unit] =
    WorkScope.check()
    val left = sources(kind)
    Either.cond(visits >= 0 && visits <= left, { sources = sources.updated(kind, left - visits) },
      s"$kind exceeds the source decode work limit")

  def available: Long = bytes
  /** A note starts with the listener's frame budget. Only the scratch that this note uses
    * affects its sampling plan. Every allocation still goes through the live request's charge.
    */
  def samplingBytes: Long =
    if Preparation.noteStart.isBound then (limits.frameBytes - (Preparation.noteStart.get() - bytes)).max(0L)
    else bytes
  /** The decoded pixels that the current visit may use. This is all the pixels that are left,
    * or, during a watcher's visit, an equal share of them, so that the parts read first leave
    * room for the rest.
    */
  def pixelRoom: Long =
    if Preparation.visit.isBound then
      val (start, share) = Preparation.visit.get()
      (share - (start - pixels)).max(0L).min(pixels)
    else pixels
  def samplesLeft: Long = samples
  def sampleRoom: Long = samples.min(samplingBytes / Preparation.BytesPerSample)
  def partsLeft: Int = parts

  def charge(memory: Long, picture: Long = 0L, sound: Long = 0L): Either[String, Unit] =
    WorkScope.check()
    if memory < 0 || memory > bytes || picture < 0 || picture > pixels || sound < 0 || sound > samples then Left("decoded media exceeds the request preparation budget")
    else if !reserve(limits.requestPreparation - bytes + memory) then
      contended.set(true)
      Left("the shared preparation budget is busy")
    else
      bytes -= memory
      pixels -= picture
      samples -= sound
      Right(())

  /** A synchronous watcher command finishes before the next one begins. Its raster, PCM and
    * token storage can be reused. The counts of decoded pixels, samples, visits and source work
    * persist.
    */
  def temporary[A](work: => A): A =
    val before = bytes
    try work finally
      bytes = before
      finished()

  /** Drop the live claim. A later preparation must reserve its peak again. */
  def finished(): Unit = reserve(0L): Unit

  def part(): Either[String, Unit] =
    Either.cond(parts > 0, { parts -= 1 }, "video exceeds the request video parts limit")

private[scallama] object Preparation:
  // Allow for scratch alongside each raster, PCM buffer and rendered prompt. Rates are chosen, not measured.
  inline val BytesPerPixel = 16L
  inline val BytesPerSample = 16L
  inline val BytesPerPromptUnit = 8L

  enum Work:
    case Image, Wave, Video
    def limit(policy: MediaLimits): Long = this match
      case Image => policy.imageSourcePixels
      case Wave  => policy.audioSourceVisits
      case Video => policy.videoSourcePixels

  def work(kind: Work, visits: Long): Either[String, Unit] =
    current.fold[Either[String, Unit]](Either.cond(visits >= 0 && visits <= kind.limit(MediaLimits.current), (), s"$kind exceeds the source decode work limit"))(_.work(kind, visits))

  private val scope = ScopedValue.newInstance[Preparation]()
  private val noteStart = ScopedValue.newInstance[Long]()
  private val visit = ScopedValue.newInstance[(Long, Long)]()
  def current: Option[Preparation] = Option.when(scope.isBound)(scope.get())
  def forNote[A](work: => A): A =
    current.fold(work)(p => noteStart.withValue(p.available)(work))
  /** Runs one look at a video, where `visits` looks, this one included, are still to come in this request. */
  def sharingPixels[A](visits: Int)(work: => A): A =
    current.fold(work)(p => visit.withValue((p.pixels, p.pixels / visits.max(1)))(work))
  def during[A](limits: ServingLimits, upload: Long, reserve: Long => Boolean = _ => true)(work: => A): A =
    scope.withValue(Preparation(limits, upload, reserve))(work)

  def finished(): Unit = current.foreach(_.finished())

  private val Base64Marker = ";base64,"

  /** Where the data begins in a `data:` URL in base64; nothing for any other URL. */
  def base64Start(url: String): Option[Int] =
    Option.when(url.startsWith("data:"))(url.indexOf(Base64Marker)).filter(_ >= 0).map(_ + Base64Marker.length)

  def attachment(text: String, from: Int): Either[String, Array[Byte]] =
    val length = text.length.toLong - from
    // The sliced text, the decoder's Latin-1 input and the decoded bytes coexist.
    current.fold[Either[String, Unit]](Right(()))(_.charge(3 * length)).flatMap { _ =>
      Try(Base64.getDecoder.decode(text.substring(from).trim)).toEither.left.map(_ => "invalid base64 attachment")
    }

  def soundLimit(maximum: Long): Long = current.fold(maximum)(p => maximum.min(p.sampleRoom))
  def reserveSound(count: Long): Either[String, Unit] =
    current.fold[Either[String, Unit]](Right(()))(_.charge(BytesPerSample * count, sound = count))

  def depth: Int = current.fold(sampling.JsonGrammar.maxDepth)(_.limits.jsonDepth)
  def prompt(units: Long): Either[Rejection, Unit] =
    current.fold[Either[Rejection, Unit]](Right(())) { request =>
      Either.cond(units <= request.limits.promptUnits, (), Rejection.PromptOverflow(units, request.limits.promptUnits))
        .flatMap(_ => request.charge(units * BytesPerPromptUnit).left.map(_ => Rejection.InvalidInput("rendered prompt exceeds the request preparation budget")))
    }
  def prompt(text: PromptText): Either[Rejection, Unit] = prompt(text.parts.iterator.map(_.content.length.toLong).sum)
