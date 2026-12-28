package scallama.vision

import scallama.model.Reading
import scallama.backend.{Backend, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}

/** The image input of Gemma 4 ("unified vision"). The picture is cut into patches. Each patch
  * becomes one input row of the language model after a linear embedding, learned positions
  * for its column and row, and a projection. There is no vision transformer; the language
  * model itself relates the patches to each other.
  *
  * This class holds what can be decided without a device: sizes and the preparation of
  * images.
  *
  * @param tokenLimit the most rows an image may take. The model's own limit applies if it is
  *                   lower.
  */
final class Gemma4Vision(val file: GgufFile, tokenLimit: Int = Int.MaxValue) extends ImageInput:
  require(file.get[String]("clip.vision.projector_type").contains(Gemma4Vision.Kind), "not a Gemma 4 image projector")

  val reading: Reading = Reading.Together
  def encoder(backend: Backend): ImageEncoder = Gemma4VisionEncoder(this, backend)

  /** Patches of the file's size are merged three by three by the embedding itself. */
  private val patchSize: Int = ImageInput.positive(file[Int]("clip.vision.patch_size"), "clip.vision.patch_size")
  private val scale: Int     = ImageInput.positive(file.get[Int]("clip.vision.projector.scale_factor").getOrElse(Gemma4Vision.DefaultScale), "clip.vision.projector.scale_factor")
  val patch: Int             = ImageInput.product(patchSize, scale, "clip.vision.projector.scale_factor")
  val patchElems: Int        = ImageInput.product(ImageInput.product(patch, patch, "clip.vision.patch_size"), 3, "clip.vision.patch_size")
  val dim: Int        = ImageInput.positive(file, "clip.vision.projection_dim")
  val maxTokens: Int  = Math.min(Gemma4Vision.MostTokens, tokenLimit)
  private[vision] val pixelCount = Math.multiplyExact(maxTokens, patchElems)
  private[vision] val stateCount = Math.multiplyExact(maxTokens, dim)
  val minTokens: Int  = Math.min(Gemma4Vision.LeastTokens, maxTokens)
  val normEps: Float  = file.get[Float]("clip.vision.attention.layer_norm_epsilon").getOrElse(Gemma4Vision.DefaultNormEps)

  val mean: IArray[Float] = ImageInput.perChannel(file, "clip.vision.image_mean", 0f)
  val std: IArray[Float]  = ImageInput.perChannel(file, "clip.vision.image_std", 1f)

  /** The size an image of `width × height` is resized to. It keeps the image's proportions
    * on whole patches, within the limits on the number of patches.
    */
  def targetSize(width: Int, height: Int): Size = Gemma4Vision.targetSize(width, height, patch, minTokens, maxTokens)
  override def frameFloor: Int                  = minTokens

  val cell: Int = patch

object Gemma4Vision:
  val Kind = "gemma4uv"

  /** Both kinds of Gemma 4 image input group patches three by three. They also use the same
    * epsilon for RMS normalization when the file omits these settings.
    */
  private[vision] inline val DefaultScale   = 3
  private[vision] inline val DefaultNormEps = 1e-6f

  /** The fewest and the most rows an image takes, the same for both kinds of Gemma 4 image input. */
  private[vision] val LeastTokens = 70
  private[vision] val MostTokens  = 1120

  /** The size an image is resized to for either kind of Gemma 4 image input. It keeps the
    * image's proportions on whole cells of side `cell`, within the limits on their number.
    */
  def targetSize(width: Int, height: Int, cell: Int, minTokens: Int, maxTokens: Int): Size =
    /** A length in whole cells, at least one. */
    def cells(length: Float, round: Float => Float): Int = Math.max(cell, round(length / cell).toInt * cell)
    /** The longer side is cut so that rounding cannot take the number of cells over the
      * limit. An extreme aspect ratio leaves the shorter side at one cell while the longer
      * one grows.
      */
    def bounded(size: Size): Size =
      val (columns, lines) = (size.width / cell, size.height / cell)
      if columns.toLong * lines <= maxTokens then size
      else if columns >= lines then Size(Math.max(1, maxTokens / lines) * cell, size.height)
      else Size(size.width, Math.max(1, maxTokens / columns) * cell)
    val nearest  = Size(cells(width.toFloat, Math.round(_).toFloat), cells(height.toFloat, Math.round(_).toFloat))
    val area     = cell.toLong * cell
    // If the upper limit is below the lower one, it is the lower limit as well, so no picture
    // is enlarged past the upper limit.
    val (lo, hi) = (Math.min(minTokens, maxTokens) * area, maxTokens * area)
    bounded {
      if nearest.area > hi then
        val shrink = Math.sqrt(height.toDouble * width / hi).toFloat
        Size(cells(width / shrink, Math.floor(_).toFloat), cells(height / shrink, Math.floor(_).toFloat))
      else if nearest.area < lo then
        val grow = Math.sqrt(lo.toDouble / (height.toDouble * width)).toFloat
        Size(cells(width * grow, Math.ceil(_).toFloat), cells(height * grow, Math.ceil(_).toFloat))
      else nearest
    }

/** Turns prepared images into input rows of the language model, on `backend`. */
final class Gemma4VisionEncoder(val model: Gemma4Vision, val backend: Backend) extends ImageEncoder:
  import model.{dim, file, patch, patchElems}

  private val weights = WeightLoader[backend.type](backend, file)

  /** The gain and bias of one of the three normalizations. */
  private final case class Norm(gain: backend.Weight, bias: backend.Weight):
    def apply(x: backend.Buf, n: Int, width: Int): Unit =
      backend.layerNorm(x, gain, bias, n, width, Gemma4VisionEncoder.LayerNormEps, x)
  private val Seq(patchNorm, embedNorm, placeNorm) =
    (1 to 3).map(i => Norm(weights.vector(s"v.patch_norm.$i.weight"), weights.vector(s"v.patch_norm.$i.bias")))

  private val embed     = weights.float32("v.patch_embd.weight")
  private val embedBias = weights.vector("v.patch_embd.bias")
  private val project   = weights.float32("mm.input_projection.weight")
  private val unitGain  = weights.ones(dim)

  // Learned positions: one table for the column of a patch, one for its row.
  private val positions = file.tensor("v.position_embd.weight")
  private val tableSize = positions.shape(1)
  private def learned(table: Int, at: Int): Array[Float] =
    val out = new Array[Float](dim)
    Dequant.range(positions, (table.toLong * tableSize + at) * dim, dim, out, 0)
    out

  private val pixels  = backend.alloc(model.pixelCount)
  private val rows    = backend.alloc(model.stateCount)
  private val scratch = backend.alloc(model.stateCount)

  /** One row of `dim` values per patch, patches row by row. */
  def encode(prepared: PreparedImage): Array[Float] =
    import prepared.columns
    val n = prepared.tokens
    require(n <= model.maxTokens && columns <= tableSize && prepared.rows <= tableSize, s"image of $n patches is too large")
    val cells = (0 until n).map(p => Cell(p % columns, p / columns))

    backend.write(pixels, prepared.image.patchPixels(patch, cells, model.mean, model.std), n * patchElems)
    patchNorm(pixels, n, patchElems)
    backend.matmul(pixels, n)(embed -> rows)
    backend.addBias(rows, embedBias, n, dim)
    embedNorm(rows, n, dim)

    val (ofColumn, ofRow) = ((0 until columns).map(learned(0, _)), (0 until prepared.rows).map(learned(1, _)))
    val places            = Array.tabulate(n * dim)(i => ofColumn(cells(i / dim).column)(i % dim) + ofRow(cells(i / dim).row)(i % dim))
    backend.write(scratch, places, n * dim)
    backend.add(rows, scratch, n * dim)
    placeNorm(rows, n, dim)

    // Root-mean-square normalization without a gain, then the projection into the model.
    backend.rmsNorm(rows, unitGain, n, dim, model.normEps, rows)
    backend.matmul(rows, n)(project -> scratch)
    backend.readArray(scratch, 0, n * dim)

object Gemma4VisionEncoder:
  /** The default of the framework the embedding was trained in. */
  private val LayerNormEps = 1e-5f
