package scallama.vision

import scallama.backend.Backend
import scallama.model.{Architecture, Reading, SourceId}
import scallama.gguf.GgufFile

/** An image made ready for an encoder: resized to whole cells, with a key that identifies the
  * view the encoder reads.
  *
  * @param columns the number of language model input rows per row of the picture
  * @param rows    the number of such rows
  * @param breaks  whether the encoder inserts one extra vector between successive rows
  * @param later   for two frames of a video that are encoded as one image, the second frame
  */
final case class PreparedImage(image: Image, columns: Int, rows: Int, digest: String, later: Option[Image] = None, breaks: Boolean = false):
  val tokens: Int =
    val cells = ImageInput.sourceRows(columns, rows, "prepared image")
    if breaks then ImageInput.sourceRows(cells + rows - 1, 1, "image with row breaks") else cells

/** How a model is shown a video. */
enum VideoReading:
  /** Frames at a few per second, each an image like any other. Now and then, the time is
    * written between them.
    */
  case Stills

  /** Two frames per second of the video, and at most `most` frames in all. The frames are
    * grouped in pairs that the encoder takes as one image. Each pair has its time in front.
    */
  case Pairs(most: Int)

/** The size of a picture in pixels. */
final case class Size(width: Int, height: Int):
  def area: Long = width.toLong * height

/** A cell in a grid of patches. */
final case class Cell(column: Int, row: Int)

/** How a model family takes images, as far as can be decided without a device. */
trait ImageInput:
  /** The side in pixels of the part of a picture that becomes one input row of the language model. */
  def cell: Int

  /** The size that an image of `width × height` is resized to. */
  def targetSize(width: Int, height: Int): Size

  /** How the language model reads the rows of an image. */
  def reading: Reading

  def encoder(backend: Backend): ImageEncoder

  /** Whether the encoder's matrices can stay in host memory, each one brought over for its
    * product, when the model's experts need that room on the device (`Backend.imageStage`).
    */
  def stagesWeights: Boolean = false

  /** Whether a model whose package includes the encoder is loaded without the encoder when the
    * device has no room for both, rather than not loaded at all.
    */
  def dispensable: Boolean = false

  /** The filter that images are resized with. */
  def filter: Image.Filter = Image.Filter.Bicubic

  /** Decodes and resizes an image file, or returns why it cannot be used. */
  def prepare(encoded: Array[Byte]): Either[String, PreparedImage] = Image.plan(encoded, model = Some(this)).flatMap { plan =>
    plan.read(encoded).map(prepared(_, plan.key(encoded)))
  }

  /** Storage for both resize passes and their filter taps, next to the decoded image. */
  def preparationBytes(source: Size): Long =
    val target = targetSize(source.width, source.height)
    ImageInput.resizeBytes(source, target)

  /** An image resized for the encoder, to at most `most` input rows. `digest` tells it apart
    * from other images.
    */
  def prepared(image: Image, digest: String, most: Int = Int.MaxValue): PreparedImage =
    val size = within(targetSize(image.width, image.height), most)
    PreparedImage(image.resized(size.width, size.height, filter), size.width / cell, size.height / cell, digest)

  /** The number of input rows of an image of `size`, which is in whole cells. */
  def rowsOf(size: Size): Int = (size.width / cell) * (size.height / cell)

  /** The fewest input rows a frame of a video is reduced to when the video has to be made
    * to fit. Below this, a model sees too little of a picture. An input whose pictures all
    * have one size sets this to that size.
    */
  def frameFloor: Int = ImageInput.FrameFloor

  /** `size` (in whole cells) made smaller, to at most `most` input rows but not below
    * `frameFloor`. Of the sizes in whole cells with that many rows, it takes the largest
    * whose proportions are close to the picture's. If there is none, it takes the one that
    * is closest.
    */
  def within(size: Size, most: Int): Size =
    val rows = Math.max(most, Math.min(frameFloor, rowsOf(size)))
    if rowsOf(size) <= rows then size
    else
      val (columns, lines) = (size.width / cell, size.height / cell)
      val smaller          = for c <- 1 to columns; l <- 1 to lines if c * l <= rows yield (c, l)
      val enough           = smaller.filter((c, l) => c * l >= Math.min(frameFloor, rows))
      /** How far the proportions of `c × l` cells are from the picture's, as the logarithm of the ratio. */
      def askew(c: Int, l: Int) = Math.abs(Math.log(c.toDouble * lines / (l.toDouble * columns)))
      val (c, l) = (if enough.nonEmpty then enough else smaller).sortBy((c, l) => (askew(c, l) > ImageInput.Askew, if askew(c, l) > ImageInput.Askew then askew(c, l) else -c * l.toDouble)).head
      Size(c * cell, l * cell)

  /** How the model is shown a video. */
  def video: VideoReading = VideoReading.Stills

  /** The size that the frames of a video of `frames` frames are resized to, when they are
    * read in pairs.
    */
  def frameSize(frames: Int, size: Size): Size = targetSize(size.width, size.height)

  /** Two frames of a video, or the last one alone, as one image: whole cells of `frameSize`. */
  def paired(first: Image, second: Option[Image], digest: String): PreparedImage =
    def whole(length: Int) = Math.max(cell, Math.rint(length.toDouble / cell).toInt * cell)
    val size               = Size(whole(first.width), whole(first.height))
    def fitted(frame: Image) = if frame.width == size.width && frame.height == size.height then frame else frame.resized(size.width, size.height, filter)
    PreparedImage(fitted(first), size.width / cell, size.height / cell, digest, second.map(fitted))

/** Turns prepared images into input rows of the language model, on a device. */
trait ImageEncoder:
  /** The rows of the image, in the order of the picture's rows. A row can be wider than the
    * model: the values after the first `dim` are added to the model's state after its first
    * layers.
    */
  def encode(image: PreparedImage): Array[Float]

object ImageInput:
  /** The number of rows in a grid that one image source can address, checked before the
    * product is narrowed to an Int.
    */
  private[vision] def sourceRows(columns: Int, rows: Int, key: String): Int =
    val count = columns.toLong * rows
    require(columns > 0 && rows > 0 && count <= SourceId.MaxRows,
      s"$key gives $columns × $rows input rows, where one source holds 1 to ${SourceId.MaxRows}")
    count.toInt

  private[scallama] def resizeBytes(source: Size, target: Size): Long =
    if source == target then 0L else
      val taps = 160L * (source.width.toLong + source.height + target.width + target.height)
      taps + 3L * target.width * source.height + 3L * target.area

  /** The fewest rows of a frame of a video. Below this, frames are left out rather than made
    * smaller.
    */
  val FrameFloor = 64

  /** How much the proportions of a frame may change when it is made smaller, as the
    * logarithm of the ratio. Above this, a size with fewer rows is preferred.
    */
  private val Askew = 0.15

  /** One value per colour channel from a file's metadata, for example the mean that pixels
    * are shifted by.
    */
  def perChannel(file: GgufFile, key: String, default: Float): IArray[Float] =
    file.get[IArray[Float]](key).filter(_.length == 3).getOrElse(IArray.fill(3)(default))

  /** The dimensions of an encoder that rotates each attention head by row and column. */
  private[vision] final class RotaryDimensions(file: GgufFile, keys: String = "clip.vision"):
    val width: Int  = positive(file, s"$keys.embedding_length")
    val heads: Int  = positive(file, s"$keys.attention.head_count")
    val layers: Int = positive(file, s"$keys.block_count")
    require(width % heads == 0, s"$keys.attention.head_count is $heads, which does not divide the embedding width $width")
    val headDim: Int = width / heads
    require(headDim % 4 == 0, s"$keys.embedding_length $width and $keys.attention.head_count $heads give a rotary head width of $headDim, which must be a multiple of four")

  def positive(file: GgufFile, key: String): Int = positive(file[Int](key), key)

  /** A positive count from a file. If the count is not positive, the error names the key it
    * was read from.
    */
  def positive(value: Int, key: String): Int =
    require(value > 0, s"$key is $value, where a positive count is needed")
    value

  /** The product of two counts, checked to fit in an Int. When it is too large, the error
    * names the key that gives them.
    */
  def product(left: Int, right: Int, key: String): Int =
    try Math.multiplyExact(left, right)
    catch case _: ArithmeticException => throw IllegalArgumentException(s"$key gives $left by $right, more than a size can hold")

  /** The kinds of image encoder that this engine runs, for any model family, as a projector
    * file names them.
    */
  val Kinds: Set[String] =
    Set(Gemma4Vision.Kind, Gemma4Tower.Kind, Lfm3Vision.Kind, Qwen3Vision.Kind, Idefics3Vision.Kind, Gemma3Vision.Kind, Lfm2Vision.Kind, MuseVision.Kind, Inkling2Vision.Kind)

  /** The kinds of image encoder that a model of `family` can use. Pixtral encoders are used
    * with several families, and each family has its own marks around a picture. So a family
    * is named here once its prompt has them.
    */
  def kinds(family: String): Set[String] =
    if Architecture.parse(family).exists(_.pixtral) then Kinds + PixtralVision.Kind else Kinds

  /** The kind of image encoder that a file says it holds. */
  def kindOf(file: GgufFile): Option[String] = file.get[String]("clip.vision.projector_type").orElse(file.get[String]("clip.projector_type"))

  /** The image input that a projector file describes, if this engine implements it.
    *
    * @param wholeLimit   the most input rows of an image that has to be evaluated in one pass
    * @param orderedLimit the most input rows of an image that is read in order
    * @param orderedFloor and the fewest such rows
    */
  def open(file: GgufFile, wholeLimit: Int, orderedLimit: Int, orderedFloor: Int): Option[ImageInput] =
    kindOf(file) match
      case Some(Gemma4Vision.Kind) => Some(Gemma4Vision(file, wholeLimit))
      case Some(Gemma4Tower.Kind)  => Some(Gemma4Tower(file, orderedLimit))
      case Some(Lfm3Vision.Kind)   => Some(Lfm3Vision(file, orderedLimit))
      case Some(Qwen3Vision.Kind)  => Some(Qwen3Vision(file, orderedLimit, orderedFloor))
      case Some(Idefics3Vision.Kind) => Some(Idefics3Vision(file))
      case Some(Gemma3Vision.Kind) => Some(Gemma3Vision(file))
      case Some(Lfm2Vision.Kind)   => Some(Lfm2Vision(file))
      case Some(MuseVision.Kind)   => Some(MuseVision(file, orderedLimit))
      case Some(PixtralVision.Kind) => Some(PixtralVision(file, orderedLimit))
      case Some(Inkling2Vision.Kind) => Some(Inkling2Vision(file, orderedLimit))
      // If this is not an encoder file, it may be a model file that holds an encoder of its own.
      case _ => file.get[String]("general.architecture").flatMap { family =>
        PixtralInside.of(file, family, orderedLimit).orElse(Qwen3Vision.inside(file, family, orderedLimit, orderedFloor))
      }
