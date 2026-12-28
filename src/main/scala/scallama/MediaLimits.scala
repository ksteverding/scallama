package scallama

/** One set of limits for decoding media, for the planner and the readers. A listener supplies
  * its startup snapshot. Standalone callers use the defaults for one file.
  */
trait MediaLimits:
  def pixels: Long
  def samples: Long
  def videoParts: Int
  final def imageSourcePixels: Long = 128_000_000L
  final def audioSourceVisits: Long = 512L << 20
  final def videoSourcePixels: Long = 32_000_000_000L
  def frameBytes: Long = 512L << 20

object MediaLimits:
  /** Standalone callers can read a 64-megapixel raster, 256 MiB of float PCM, or index up
    * to 256 video parts. Larger photos can still fit by sampling during decode.
    */
  val standalone: MediaLimits = new MediaLimits:
    val pixels = 64_000_000L
    val samples = 64L << 20
    val videoParts = 256

  def current: MediaLimits = Preparation.current.fold(standalone)(_.limits)
  def ImagePixels: Long = current.pixels
  def ImageSourcePixels: Long = current.imageSourcePixels
  def AudioSamples: Long = current.samples
  def AudioSourceVisits: Long = current.audioSourceVisits
  def VideoParts: Int = current.videoParts
  def VideoFrameBytes: Long = current.frameBytes
