package scallama

import scallama.audio.SoundEncoder
import scallama.backend.MemoryFault
import scallama.model.{Input, Rows, SourceId}
import scallama.vision.ImageEncoder
import java.util.concurrent.CancellationException

/** The rows of the images and sounds in prompts. They are encoded when a pass first needs
  * them and kept for the passes after it: the last `SourceRows.FileStore` sources. Belongs to the
  * engine's thread.
  *
  * @param eyes the image encoder, for models that take images
  * @param ears the sound encoder, for models that take sound
  */
private final class SourceRows(eyes: Option[ImageEncoder], ears: Option[SoundEncoder]):
  private val encoded = Lru[(SourceId, String), Rows](SourceRows.Kept)

  /** The rows of those `sources` that `pending` still refers to. Sources that are not kept
    * are encoded now. `progressed` is called after each source.
    */
  def of(sources: Seq[(SourceId, Prepared)], pending: Array[Input], cancelled: => Boolean, progressed: () => Unit = () => ()): Map[SourceId, Rows] =
    val needed = pending.flatMap(_.source).toSet
    sources.collect { case (number, prepared) if needed(number) =>
      if cancelled then throw CancellationException("media encoding cancelled")
      val rows = encoded.getOrElseUpdate((number, prepared.key)) {
        // The prompt encoder only prepares what this engine has an encoder for.
        try (prepared, eyes, ears) match
          case (Prepared.Picture(image, columns), Some(encoder), _)    => Rows(encoder.encode(image), columns)
          case (Prepared.Sound(audio, first, count), _, Some(encoder)) => Rows(encoder.encode(audio, first, count))
          case _                                                       => throw IllegalStateException(s"no encoder for $prepared")
        catch
          case error: OutOfMemoryError if MemoryFault.canRecover(error) => throw SourceRows.EncodingFailure(error)
          case error if MemoryFault.allocationFailed(error) => throw SourceRows.DeviceShortage(error)
      }
      progressed()
      number -> rows
    }.toMap

private object SourceRows:
  final class EncodingFailure(val error: OutOfMemoryError) extends RuntimeException(error)

  /** The workspace was too large for this input. Faults from the decoder and from user
    * callbacks stay on their usual failure paths.
    */
  final class DeviceShortage(cause: Throwable) extends RuntimeException(cause):
    def reason: Rejection = Rejection.OutOfMemory(Messages.text(cause))

  /** Sources whose encoded rows are kept (up to 38 MB each). */
  val Kept = 8
