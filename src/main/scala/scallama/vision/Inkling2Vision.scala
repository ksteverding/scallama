package scallama.vision

import scallama.Sizes
import scallama.loop
import scallama.backend.{Activation, AxisPositions, Backend, KvLayout, RopePairing}
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.Reading
import java.util.Arrays

/** The image input of Inkling 2: a vision transformer over patches of 20 pixels, with learned
  * positions, queries and keys rotated by column and row, and one row more that stands for the
  * whole picture and is dropped at the end. Two by two patches become one input row of the
  * language model, which reads the rows of an image in order.
  *
  * A picture keeps its size: it sits at the upper left of a grid of whole cells. A picture is
  * made smaller only when it has more cells than an image may take.
  *
  * @param tokenLimit most input rows an image may take
  */
final class Inkling2Vision(val file: GgufFile, tokenLimit: Int = Int.MaxValue) extends ImageInput:
  require(file.get[String]("clip.vision.projector_type").contains(Inkling2Vision.Kind), "not the image encoder of Inkling 2")

  val patch: Int     = ImageInput.positive(file, "clip.vision.patch_size")
  val merge: Int     = ImageInput.positive(file, "clip.vision.spatial_merge_size")
  val cell: Int      = ImageInput.product(patch, merge, "clip.vision.spatial_merge_size")
  private val rotary = ImageInput.RotaryDimensions(file)
  export rotary.{headDim, heads, layers, width}
  /** Width of an input row of the language model. */
  val dim: Int       = ImageInput.positive(file, "clip.vision.projection_dim")
  val normEps: Float = file.get[Float]("clip.vision.attention.layer_norm_epsilon").getOrElse(1e-5f)
  val maxTokens: Int = Math.min(Inkling2Vision.MostTokens, tokenLimit)

  val mean: IArray[Float] = ImageInput.perChannel(file, "clip.vision.image_mean", 0.5f)
  val std: IArray[Float]  = ImageInput.perChannel(file, "clip.vision.image_std", 0.5f)

  override def stagesWeights: Boolean = true
  override def dispensable: Boolean = true
  val reading: Reading = Reading.InOrder
  def encoder(backend: Backend): ImageEncoder = Inkling2VisionEncoder(this, backend)

  /** The grid around a picture of this size, if an image may take that many cells. */
  private def around(width: Int, height: Int): Option[Size] =
    val (columns, rows) = (Math.ceilDiv(width, cell), Math.ceilDiv(height, cell))
    Option.when(columns.toLong * rows <= maxTokens)(Size(columns * cell, rows * cell))

  def targetSize(width: Int, height: Int): Size =
    around(width, height).getOrElse(Qwen3Vision.targetSize(width, height, cell, 1, maxTokens))

  override def preparationBytes(source: Size): Long =
    if around(source.width, source.height).isDefined then 0L else super.preparationBytes(source)

  /** The picture as it is when its grid is one an image may have; the encoder fills what is beyond its edge. */
  override def prepared(image: Image, digest: String, most: Int): PreparedImage =
    around(image.width, image.height).filter(rowsOf(_) <= most)
      .fold(super.prepared(image, digest, most))(grid => PreparedImage(image, grid.width / cell, grid.height / cell, digest))

object Inkling2Vision:
  val Kind = "inkling2v"

  /** Most input rows of a picture. The model's publisher names no limit; other implementations
    * that run the model use this limit.
    */
  private val MostTokens = 4096

/** Runs the vision transformer on `backend`. */
final class Inkling2VisionEncoder(val model: Inkling2Vision, val backend: Backend) extends ImageEncoder:
  import model.{dim, file, headDim, heads, layers, merge, normEps, patch, width}

  private val group   = Sizes.elements(merge, merge) // patches per input row of the language model
  private val maxRows = model.maxTokens
  /** The number of patch states for so many input rows, plus the row that stands for the picture. */
  private def states(rows: Int): Int = Math.multiplyExact(rows, group) + 1

  private val vit = VisionTransformer[backend.type](backend, file, width, heads, layers, normEps, states(maxRows), perImage = true, activation = Activation.GeluErf)
  private val beforeLayers = vit.Norm("v.pre_ln")

  // Two matrix products turn the states of four patches into the language model's width, without biases.
  private val Seq(joining, leaving) = Seq("mm.1", "mm.2").map(name => vit.tensor(s"$name.weight"))
  private val middle                = joining.rows
  require(joining.cols == group.toLong * width && leaving.cols == middle && leaving.rows == dim,
    s"the projector turns ${joining.cols} values into $middle and ${leaving.cols} into ${leaving.rows}, where the encoder gives ${group * width} and the language model takes $dim")
  private val (first, second) = (vit.product("mm.1"), vit.product("mm.2"))

  private val positions = Dequant.all(vit.tensor("v.position_embd.weight"))
  private val tableSide = Math.round(Math.sqrt(positions.length.toDouble / width)).toInt
  require(tableSide.toLong * tableSide * width == positions.length, s"v.position_embd.weight has ${positions.length / width} positions, which are no square")
  private val whole = Dequant.all(vit.tensor("v.class_embd")).lazyZip(Dequant.all(vit.tensor("v.class_position_embd.weight"))).map(_ + _)

  // Neighbouring components rotate together. The first half of the pairs are rotated by the column
  // of a patch and the second half by its row, both counted from one. Each half has its own run of
  // frequencies.
  private val quarter     = headDim / 4
  private val frequencies = Array.tabulate(headDim / 2)(pair => Math.pow(Inkling2VisionEncoder.RotaryBase, -(pair % quarter).toDouble / quarter))
  private val axes        = Array.tabulate(headDim / 2)(pair => if pair < quarter then 0 else 1)

  private def layout(rows: Int): KvLayout = KvLayout.dense(states(rows), Seq(width))
  private def workspace(rows: Int, take: Int => backend.Buf, cache: backend.KvCache): vit.Patches =
    vit.Patches(states(rows), take, cache, Math.ceilDiv(middle, group), Math.ceilDiv(dim, group))
  // An encoder that shares the card with the experts leaves its workspace to them between images.
  private val held = Option.unless(vit.temporary)(workspace(maxRows, backend.alloc, backend.kvCache(layout(maxRows))))

  /** The learned positions of `cells`, and after them the row for the whole picture. */
  private def learned(cells: IndexedSeq[Cell], columns: Int, rows: Int): Array[Float] =
    val (across, down) = (Inkling2VisionEncoder.shares(columns, tableSide), Inkling2VisionEncoder.shares(rows, tableSide))
    val out            = new Array[Float](Sizes.elements(cells.length + 1, width))
    for (cell, i) <- cells.zipWithIndex; y <- down(cell.row); x <- across(cell.column) do
      val from  = (y.entry * tableSide + x.entry) * width
      val share = y.share * x.share
      loop(width)(d => out(i * width + d) += share * positions(from + d))
    System.arraycopy(whole, 0, out, cells.length * width, width)
    out

  def encode(prepared: PreparedImage): Array[Float] =
    val rows = prepared.tokens
    require(rows <= maxRows, s"image of $rows input rows exceeds the limit of $maxRows")
    held match
      case Some(patches) => encode(prepared, patches)
      case None          => backend.imagePass(layout(rows))((take, cache) => encode(prepared, workspace(rows, take, cache)))

  private def encode(prepared: PreparedImage, patches: vit.Patches): Array[Float] =
    import patches.{intermediate, joined, projected, x}
    val rows             = prepared.tokens
    val (columns, lines) = (prepared.columns * merge, prepared.rows * merge)
    val cells            = for row <- 0 until lines; column <- 0 until columns yield Cell(column, row)
    // The row for the whole picture comes last here, and first in the publisher's encoder. Every row
    // sees all the others, and their positions are what tell the rows apart. This row has no pixels.
    val n      = cells.length + 1
    val pixels = prepared.image.patchPixels(patch, cells, model.mean, model.std, Inkling2VisionEncoder.Beyond)
    patches.embed(Arrays.copyOf(pixels, n * vit.patchElems), n)
    patches.add(learned(cells, columns, lines), n)
    beforeLayers(x, n, width, x)
    val places = AxisPositions(cells.toArray.flatMap(at => Array(at.column + 1, at.row + 1, 0)) ++ Array(0, 0, 0), axes)
    patches.run(n, Some((places, frequencies)), pairing = RopePairing.Adjacent)()

    patches.mergePatches(columns, lines, merge, joined)
    first(joined, rows, intermediate)
    backend.activate(intermediate, rows * middle, Activation.GeluErf)
    second(intermediate, rows, projected)
    backend.readArray(projected, 0, rows * dim)

object Inkling2VisionEncoder:
  private val RotaryBase = 10000.0
  /** What a pixel beyond the picture's edge counts as, where black is 0 and white 255. */
  private val Beyond = -1f

  /** What an entry of the table contributes to a position. */
  private final case class Share(entry: Int, share: Float)

  /** For each of the `size` positions along one side, the entries of a table of `side` that it lies
    * between. Beyond the middle of the last entry, it gets that entry alone.
    */
  private def shares(size: Int, side: Int): IndexedSeq[Seq[Share]] =
    (0 until size).map { at =>
      val exact = Math.clamp((at + 0.5f) * side / size - 0.5f, 0f, side - 1f)
      val low   = exact.toInt
      Seq(Share(low, 1 - (exact - low)), Share(low + 1, exact - low)).filter(_.share > 0)
    }
