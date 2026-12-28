package scallama.vision

import scallama.sumOf
import scallama.model.Reading
import scallama.backend.Backend
import scallama.gguf.{Dequant, GgufFile}

/** The image input of Gemma 3: every image is brought to one square size and goes through a
  * vision transformer (SigLIP) over patches of 14 pixels with learned positions. The patches'
  * states are averaged four by four in each direction, normalized and projected, which gives
  * 256 input rows of the language model whatever the picture.
  */
final class Gemma3Vision(val file: GgufFile) extends ImageInput:
  require(file.get[String]("clip.vision.projector_type").orElse(file.get[String]("clip.projector_type")).contains(Gemma3Vision.Kind), "not a Gemma 3 image projector")

  val patch: Int     = ImageInput.positive(file[Int]("clip.vision.patch_size"), "clip.vision.patch_size")
  val side: Int      = ImageInput.positive(file[Int]("clip.vision.image_size"), "clip.vision.image_size")
  val pool: Int      = ImageInput.positive(file.get[Int]("clip.vision.projector.scale_factor").getOrElse(4), "clip.vision.projector.scale_factor")
  val cell: Int      = ImageInput.product(patch, pool, "clip.vision.projector.scale_factor")
  val width: Int     = ImageInput.positive(file[Int]("clip.vision.embedding_length"), "clip.vision.embedding_length")
  val heads: Int     = ImageInput.positive(file[Int]("clip.vision.attention.head_count"), "clip.vision.attention.head_count")
  val layers: Int    = file[Int]("clip.vision.block_count")
  val normEps: Float = file.get[Float]("clip.vision.attention.layer_norm_epsilon").getOrElse(1e-6f)
  require(layers >= 0, s"clip.vision.block_count is $layers, where a count of layers cannot be negative")
  /** Patches along a side of the image, and the groups of them that become input rows. A side
    * that is not whole patches or whole groups is read up to the last whole one, as the
    * encoder has always read it: the partial border is cropped.
    */
  val across: Int    = side / patch
  val groups: Int    = across / pool
  require(across > 0, s"clip.vision.image_size is $side, which is smaller than one patch of $patch")
  require(groups > 0, s"clip.vision.image_size is $side, whose $across patches are fewer than one group of $pool")
  try Math.multiplyExact(across, across)
  catch case _: ArithmeticException => throw IllegalArgumentException("clip.vision.image_size and patch_size give more patches than a count can hold")

  val mean: IArray[Float] = ImageInput.perChannel(file, "clip.vision.image_mean", Image.HalfRange)
  val std: IArray[Float]  = ImageInput.perChannel(file, "clip.vision.image_std", Image.HalfRange)

  val reading: Reading = Reading.Together
  def encoder(backend: Backend): ImageEncoder = Gemma3VisionEncoder(this, backend)

  private[vision] lazy val projection = file.tensor("mm.input_projection.weight")
  private[vision] def transposed: Boolean = projection.rows == width
  private[vision] def projectedWidth: Int = if transposed then projection.cols else projection.rows

  /** Additional heap used while encoding. The team, the encoder buffers and its vectors
    * are already live when the decoder takes its admission reading.
    */
  private[scallama] def encodingHeap: Long =
    val cells = (side / patch).toLong * (side / patch)
    val workers = java.util.concurrent.ForkJoinPool.getCommonPoolParallelism.toLong + 1
    val attention = workers.min(cells * heads) * (4 * cells + 8L * (width / heads))
    val pixels = 12L * side * side
    val pooling = 4 * cells * width + 4L * frameFloor * (width.toLong + projectedWidth)
    pixels.max(attention).max(pooling)

  /** Always the model's square, whatever the proportions of the picture. */
  def targetSize(width: Int, height: Int): Size = Size(side, side)
  override val frameFloor: Int                  = ImageInput.sourceRows(groups, groups, "clip.vision.image_size")
  override def filter: Image.Filter                   = Image.Filter.Bilinear

object Gemma3Vision:
  val Kind = "gemma3"

/** Runs the vision transformer on `backend`. */
final class Gemma3VisionEncoder(val model: Gemma3Vision, val backend: Backend) extends ImageEncoder:
  import model.{file, patch, pool, width}

  private val grid = model.across // patches per side
  private val n    = grid * grid
  private val side = model.groups // input rows per side
  private val rows = model.frameFloor
  private val vit  = VisionTransformer[backend.type](backend, file, width, model.heads, model.layers, model.normEps, n)

  private val positions = Dequant.all(file.tensor("v.position_embd.weight"))
  require(positions.length == n * width, "the position table does not match the image size")
  private val postNorm = vit.Norm("v.post_ln")
  private val gain     = vit.weights.vector("mm.soft_emb_norm.weight")
  // Stored from the model's width to the encoder's, that is, transposed.
  private val project    = vit.weights.product(model.projection, 0, model.projection.rows, transposed = model.transposed)
  private val dim        = model.projectedWidth
  private val pooled     = backend.alloc(rows * width)
  private val result     = backend.alloc(rows * dim)
  private val cells      = (0 until n).map(i => Cell(i % grid, i / grid))

  def encode(prepared: PreparedImage): Array[Float] =
    vit.embed(prepared.image.patchPixels(patch, cells, model.mean, model.std), n)
    vit.add(positions, n)
    vit.run(n)()
    postNorm(vit.x, n, width, vit.x)

    // The mean of each square of pool × pool patches.
    val states = new Array[Float](n * width)
    backend.read(vit.x, 0, states)
    val means = Array.tabulate(rows * width) { i =>
      val (row, d)  = (i / width, i % width)
      val (top, left) = (row / side * pool, row % side * pool)
      (sumOf(pool * pool)(j => states(((top + j / pool) * grid + left + j % pool) * width + d)) / (pool * pool)).toFloat
    }
    backend.write(pooled, means, means.length)
    backend.rmsNorm(pooled, gain, rows, width, model.normEps, pooled)
    backend.matmul(pooled, rows)(project -> result)
    val out = new Array[Float](rows * dim)
    backend.read(result, 0, out)
    out
