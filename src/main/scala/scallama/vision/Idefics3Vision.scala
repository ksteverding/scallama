package scallama.vision

import scallama.Sizes
import scallama.backend.Backend
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.Reading

/** SmolVLM reads a grid of square SigLIP tiles, followed by an overview of the whole image.
  * Each group of neighbouring patches becomes one ordinary position of the causal language
  * model.
  */
final class Idefics3Vision(val file: GgufFile) extends ImageInput:
  val side: Int      = ImageInput.positive(file[Int]("clip.vision.image_size"), "clip.vision.image_size")
  val patch: Int     = ImageInput.positive(file[Int]("clip.vision.patch_size"), "clip.vision.patch_size")
  val merge: Int     = ImageInput.positive(file[Int]("clip.vision.projector.scale_factor"), "clip.vision.projector.scale_factor")
  val cell: Int      = ImageInput.product(patch, merge, "clip.vision.projector.scale_factor")
  val width: Int     = ImageInput.positive(file[Int]("clip.vision.embedding_length"), "clip.vision.embedding_length")
  val heads: Int     = ImageInput.positive(file[Int]("clip.vision.attention.head_count"), "clip.vision.attention.head_count")
  val layers: Int    = file[Int]("clip.vision.block_count")
  val eps: Float     = file[Float]("clip.vision.attention.layer_norm_epsilon")
  val mean           = ImageInput.perChannel(file, "clip.vision.image_mean", Image.HalfRange)
  val std            = ImageInput.perChannel(file, "clip.vision.image_std", Image.HalfRange)
  val reading        = Reading.InOrder
  private val edge   = file.get[Int]("clip.vision.preproc_image_size").filter(_ > 0)
  require(layers >= 0, s"clip.vision.block_count is $layers, where a count of layers cannot be negative")
  require(side % cell == 0, s"clip.vision.image_size is $side, which is not whole tiles of $cell")

  def targetSize(width: Int, height: Int): Size = Size(side, side)
  override def preparationBytes(source: Size): Long =
    val layout = grid(source)
    val tiles = Size(layout.width * side, layout.height * side)
    val first = edge.fold(tiles)(scaledSize(source, _))
    ImageInput.resizeBytes(source, first) + ImageInput.resizeBytes(first, tiles) +
      ImageInput.resizeBytes(tiles, Size(side, side)) + 9L * tiles.area + 3L * side * side

  override val frameFloor: Int = ImageInput.sourceRows(side / cell, side / cell, "clip.vision.image_size")
  def encoder(backend: Backend): ImageEncoder = Idefics3VisionEncoder(this, backend)

  private def scaledSize(size: Size, longest: Int): Size =
    def short(n: Int, other: Int) =
      val scaled = Math.max(1, (longest.toDouble * n / other).toInt)
      scaled + scaled % 2
    if size.width >= size.height then Size(longest, short(size.height, size.width))
    else Size(short(size.width, size.height), longest)

  /** The grid of local tiles, before allocating or resampling any pixels. */
  def grid(size: Size): Size = edge match
    case None =>
      def tiles(n: Int) = Math.max(1, Math.round(n.toFloat / side))
      Size(tiles(size.width), tiles(size.height))
    case Some(longest) =>
      val scaled = scaledSize(size, longest)
      Size(Math.ceilDiv(scaled.width, side), Math.ceilDiv(scaled.height, side))

  /** The text before each view, in reading order. A coordinate beyond the vocabulary's named
    * markers is tokenized as ordinary text, as it is in libmtmd.
    */
  def prefixes(grid: Size): IndexedSeq[String] =
    val tiles = for row <- 0 until grid.height; col <- 0 until grid.width yield
      val line = if row > 0 && col == 0 then "\n" else ""
      s"$line<fake_token_around_image><row_${row + 1}_col_${col + 1}>"
    tiles :+ "\n\n<fake_token_around_image><global-img>"

  /** Older GGUFs align the dimensions to the nearest tile and letterbox the picture into
    * that grid. Files with a processor edge first scale the longer side to that edge. They
    * then stretch the result to whole tiles. The overview is always one square.
    */
  def views(image: Image, digest: String): Seq[(String, PreparedImage)] =
    val original = Size(image.width, image.height)
    val layout = grid(original)
    val size = Size(layout.width * side, layout.height * side)
    val (refined, overview) = edge match
      case None =>
        val scale = Math.min(size.width.toFloat / image.width, size.height.toFloat / image.height)
        val w = Math.min(size.width, Math.ceil(image.width * scale).toInt)
        val h = Math.min(size.height, Math.ceil(image.height * scale).toInt)
        val fit = image.resized(w, h)
        val tiled = if w == size.width && h == size.height then fit else
          val rgb = new Array[Byte](scallama.Sizes.rgbSize(size.width, size.height))
          for y <- 0 until h do
            val start = ((y + (size.height - h) / 2) * size.width + (size.width - w) / 2) * 3
            System.arraycopy(fit.rgb, y * w * 3, rgb, start, w * 3)
          Image(size.width, size.height, rgb)
        (tiled, image.resized(side, side))
      case Some(longest) =>
        val initial = scaledSize(original, longest)
        val scaled = image.resized(initial.width, initial.height, Image.Filter.Lanczos)
        val tiled = scaled.resized(size.width, size.height, Image.Filter.Lanczos)
        (tiled, tiled.resized(side, side, Image.Filter.Lanczos))

    def view(pixels: Image, key: String) = PreparedImage(pixels, side / cell, side / cell, s"$digest/$key")
    val tiles = for row <- 0 until layout.height; col <- 0 until layout.width yield
      view(refined.cropped(col * side, row * side, side, side), s"$row/$col")
    prefixes(layout).zip(tiles :+ view(overview, "overview"))

object Idefics3Vision:
  val Kind = "idefics3"

private final class Idefics3VisionEncoder(model: Idefics3Vision, backend: Backend) extends ImageEncoder:
  import model.{file, merge, patch, side, width}
  private val grid = side / patch
  private val n = Sizes.elements(grid, grid)
  private val rows = model.frameFloor
  private val vit = VisionTransformer[backend.type](backend, file, width, model.heads, model.layers, model.eps, n)
  private val positions = Dequant.all(file.tensor("v.position_embd.weight"))
  require(positions.length == n.toLong * width, "Idefics3 position count differs from its patch count")
  private val post = vit.Norm("v.post_ln")
  private val project = vit.weights.half("mm.model.fc.weight")
  private val dim = file.tensor("mm.model.fc.weight").rows
  private val merged = backend.alloc(Sizes.elements(n, width))
  private val result = backend.alloc(Sizes.elements(rows, dim))
  private val cells = (0 until n).map(i => Cell(i % grid, i / grid))

  def encode(prepared: PreparedImage): Array[Float] =
    vit.embed(prepared.image.patchPixels(patch, cells, model.mean, model.std), n)
    vit.add(positions, n)
    vit.run(n)()
    post(vit.x, n, width, vit.x)
    vit.mergePatches(grid, grid, merge, merged)
    backend.matmul(merged, rows)(project -> result)
    backend.readArray(result, 0, rows * dim)
