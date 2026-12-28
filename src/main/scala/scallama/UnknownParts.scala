package scallama

import scallama.audio.{AudioInput, Lfm3Voice}
import scallama.gguf.GgufFile
import scallama.vision.ImageInput
import scala.annotation.unroll

/** The parts that come with a model and that the engine does not know, by the kinds named in
  * its file. The model runs without such a part, and this is said once at load (`lines`). A
  * request that needs the part is refused with a sentence that says the same.
  *
  * @param images the kind of an encoder for images
  * @param sound  the kind of an encoder for sound
  * @param voice  the kind of what makes speech
  * @param crowded whether the engine knows the encoder for images and left it out for lack of memory
  * @param missing whether the model takes images with an encoder in a separate file, which was not named
  */
final case class UnknownParts(model: String = "", images: Option[String] = None, sound: Option[String] = None, voice: Option[String] = None,
    crowded: Boolean = false, @unroll missing: Boolean = false):
  import UnknownParts.*

  def lines: Seq[String] = (images.map(Eyes -> _) ++ sound.map(Ears -> _) ++ voice.map(Voice -> _)).map(Messages.unknownPart(model, _, _)).toSeq ++
    Option.when(crowded)(Messages.encoderLeftOut(model))

  /** What a request with an image or a video is refused with when the encoder is the reason. */
  def noImages: Option[String] = images.map(Messages.partNeeded(model, "cannot be given images or video", Eyes, _)).orElse(Option.when(crowded)(Messages.noRoomForEncoder(model)))
    .orElse(Option.when(missing)(Messages.projectorMissing(model)))
  def noSound: Option[String]  = sound.map(Messages.partNeeded(model, "cannot be given sound", Ears, _))
  def noSpeech: Option[String] = voice.map(Messages.partNeeded(model, "does not speak", Voice, _))

object UnknownParts:
  val Nothing: UnknownParts = UnknownParts()

  private val Eyes  = "an encoder for images"
  private val Ears  = "an encoder for sound"
  private val Voice = "a voice"

  /** @param media what the model's encoder file says about the encoders, if the model has such a file
    * @param sees  whether the engine runs an image encoder for the model; `hears` and `speaks`
    *              say the same for sound and speech
    * @param kinds the kinds of image encoder that the engine runs with the model's family
    */
  def of(model: String, media: Option[GgufFile], sees: Boolean, hears: Boolean, speaks: Boolean, @unroll kinds: Set[String] = ImageInput.Kinds): UnknownParts =
    def kind(keys: String*) = media.flatMap(file => keys.flatMap(file.get[String](_)).headOption)
    UnknownParts(
      model,
      images = kind("clip.vision.projector_type", "clip.projector_type").filter(found => !sees && !kinds(found)),
      sound = kind("clip.audio.projector_type").filter(found => !hears && !AudioInput.Kinds(found)),
      voice = kind("clip.gen.audio.projector_type").filter(found => !speaks && found != Lfm3Voice.Kind),
    )
