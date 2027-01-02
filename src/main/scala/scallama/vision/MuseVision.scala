package scallama.vision

import scallama.Sizes
import scallama.{loop, unitRms}
import scallama.backend.{Activation, AxisPositions, Backend, KvLayout, RopePairing, Span}
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.Reading

/** The image input of Muse Glimmer 1.5. It is a vision transformer over patches of 14 pixels
  * with learned positions. Queries and keys are rotated by the column and the row of a patch.
  * In three of four layers, a patch sees the patches in its 32 by 32 window. In every fourth
  * layer, and in the last layer, it sees all patches. Two by two patches become one input row
  * of the language model, which reads the rows of an image in order.
  *
  * Release 1.0 has the same tensors, with the table of positions the other way round under
  * another kind. It is not run here.
  *
  * @param tokenLimit the most input rows an image may take
  */
final class MuseVision(val file: GgufFile, tokenLimit: Int = Int.MaxValue) extends ImageInput:
  require(file.get[String]("clip.vision.projector_type").contains(MuseVision.Kind), "not the image encoder of Muse Glimmer 1.5")

  val patch: Int     = ImageInput.positive(file, "clip.vision.patch_size")
  val merge: Int     = ImageInput.positive(file, "clip.vision.spatial_merge_size")
  val cell: Int      = ImageInput.product(patch, merge, "clip.vision.spatial_merge_size")
  private val rotary = ImageInput.RotaryDimensions(file)
  export rotary.{headDim, heads, layers, width}
  /** Width of an input row of the language model. */
  val dim: Int       = ImageInput.positive(file, "clip.vision.projection_dim")
  val normEps: Float = file.get[Float]("clip.vision.attention.layer_norm_epsilon").getOrElse(1e-5f)
  val maxTokens: Int = Math.min(MuseVision.MostTokens, tokenLimit)

  val mean: IArray[Float] = ImageInput.perChannel(file, "clip.vision.image_mean", Image.HalfRange)
  val std: IArray[Float]  = ImageInput.perChannel(file, "clip.vision.image_std", Image.HalfRange)

  override def filter: Image.Filter = Image.Filter.Lanczos
  override def dispensable: Boolean = true
  val reading: Reading = Reading.InOrder
  def encoder(backend: Backend): ImageEncoder = MuseVisionEncoder(this, backend)

  def targetSize(width: Int, height: Int): Size = MuseVision.targetSize(width, height, cell, maxTokens)

object MuseVision:
  val Kind = "muse-glimmer-1.5"

  /** Most input rows of a picture the model was trained with. */
  private val MostTokens = 4096

  /** The size in whole cells whose proportions are closest to the picture's. It chooses among
    * grids near the picture's own size, or near the largest grid with the picture's proportions
    * that `maxTokens` cells allow. If two grids are equally close, it takes the one with more
    * cells.
    */
  def targetSize(width: Int, height: Int, cell: Int, maxTokens: Int): Size =
    val (columns, rows) = (width.toDouble / cell, height.toDouble / cell)
    val ratio           = columns / rows
    val idealRows       = if columns * rows > maxTokens then Math.sqrt(maxTokens / ratio) else rows
    val idealColumns    = if columns * rows > maxTokens then idealRows * ratio else columns
    def beside(length: Double) = Seq(Math.floor(length).toInt, Math.ceil(length).toInt).distinct
    val near =
      for r <- beside(idealRows); c <- beside(idealColumns) if r >= 1 && c >= 1 && r.toLong * c <= maxTokens yield Size(c, r)
    // A strip thinner than a cell has no such grid once its length alone passes the limit.
    val grid = near.minByOption(g => (Math.abs(g.height.toDouble / g.width - height.toDouble / width), -g.area))
      .getOrElse(if width > height then Size(maxTokens, 1) else Size(1, maxTokens))
    Size(grid.width * cell, grid.height * cell)

  /** The patches of a grid, window by window and row by row inside each window. Each window is
    * `side` by `side` cells. Windows at the right and lower edge are smaller.
    */
  private[vision] def windows(columns: Int, rows: Int, side: Int): Seq[Seq[Cell]] =
    for top <- 0 until rows by side; left <- 0 until columns by side yield
      for row <- top until Math.min(rows, top + side); column <- left until Math.min(columns, left + side) yield Cell(column, row)

/** Runs the vision transformer on `backend`. */
final class MuseVisionEncoder(val model: MuseVision, val backend: Backend) extends ImageEncoder:
  import model.{dim, file, headDim, heads, layers, merge, normEps, patch, width}

  private val group    = Sizes.elements(merge, merge) // patches per input row of the language model
  private val maxCells = Math.multiplyExact(model.maxTokens, group)
  private val vit      = VisionTransformer[backend.type](backend, file, width, heads, layers, normEps, maxCells, perImage = true,
    activation = Activation.GeluErf, asStored = true)
  private val beforeLayers = vit.Norm("v.pre_ln")
  private val afterLayers  = vit.Norm("v.post_ln")

  // Three matrix products from four patches' states to the language model's width, without biases.
  private val projector = Seq("mm.0", "mm.1", "mm.2").map(name => vit.tensor(s"$name.weight"))
  private val middle    = projector.head.rows
  require(projector.head.cols == group.toLong * width && projector.last.rows == dim,
    s"the projector turns ${projector.head.cols} values into ${projector.last.rows}, where the encoder gives ${group * width} and the language model takes $dim")
  // The second product is written over the input that the first product read.
  require(projector.init.forall(_.rows <= group * width), s"the projector is ${projector.init.map(_.rows).max} values wide inside, and there is room for ${group * width}")
  private val Seq(first, second, third) = projector.map(vit.stored(_))

  private val positions = Dequant.all(vit.tensor("v.position_embd.weight"))
  private val tableSide = Math.round(Math.sqrt(positions.length.toDouble / width)).toInt

  // The first half of the rotary pairs rotates by the column of a patch, and the second half
  // rotates by the row of the patch. Both are counted from one. Each half has its own run of
  // frequencies.
  // A projector file stores the rows of queries and keys so that the two parts of a pair are
  // neighbours. In the published weights, the two parts of a pair are half a head apart.
  private val quarter     = headDim / 4
  private val frequencies = Array.tabulate(headDim / 2)(pair => Math.pow(MuseVisionEncoder.RotaryBase, -(pair % quarter).toDouble / quarter))
  private val axes        = Array.tabulate(headDim / 2)(pair => if pair < quarter then 0 else 1)

  private val patches = vit.Patches(maxCells, backend.alloc, backend.kvCache(KvLayout.dense(maxCells, Seq(width))),
    Math.ceilDiv(middle, group), Math.ceilDiv(dim, group))

  /** The learned positions of `cells`. Bilinear interpolation brings the position table to the
    * size of the grid. It interpolates between the middles of the table's entries. Entries
    * beyond the table's edges contribute nothing.
    */
  private def learned(cells: Seq[Cell], columns: Int, rows: Int): Array[Float] =
    val (across, down) = (MuseVisionEncoder.shares(columns, tableSide), MuseVisionEncoder.shares(rows, tableSide))
    val out            = new Array[Float](Sizes.elements(cells.length, width))
    for (cell, i) <- cells.zipWithIndex; y <- down(cell.row); x <- across(cell.column) do
      val from  = (y.entry * tableSide + x.entry) * width
      val share = y.share * x.share
      loop(width)(d => out(i * width + d) += share * positions(from + d))
    out

  /** Whether every patch sees all others in this layer, not just those of its window. */
  private def whole(layer: Int): Boolean = (layer + 1) % MuseVisionEncoder.WholeEvery == 0 || layer == layers - 1

  def encode(prepared: PreparedImage): Array[Float] = encode(prepared, (_, _) => ())

  /** @param observe called with the number of each layer and with the states after that layer.
    *                The states hold one row per patch, in the order of the windows. It is used
    *                for a check against another implementation.
    */
  private[scallama] def encode(prepared: PreparedImage, observe: (Int, () => Array[Float]) => Unit): Array[Float] =
    val rows = prepared.tokens
    require(rows <= model.maxTokens, s"image of $rows input rows exceeds the limit of ${model.maxTokens}")
    val (columns, gridRows) = (prepared.columns * merge, prepared.rows * merge)
    val windows = MuseVision.windows(columns, gridRows, tableSide)
    val cells   = windows.flatten.toIndexedSeq
    val n       = cells.length
    val spans   = windows.scanLeft(0)(_ + _.length).zip(windows).map((from, window) => Span(from, window.length, 0, causal = false))
    def states() =
      backend.readArray(patches.x, 0, n * width)

    patches.embed(prepared.image.patchPixels(patch, cells, model.mean, model.std), n)
    patches.add(learned(cells, columns, gridRows), n)
    beforeLayers(patches.x, n, width, patches.x)
    val places = AxisPositions(cells.toArray.flatMap(at => Array(at.column + 1, at.row + 1, 0)), axes)
    patches.run(n, Some((places, frequencies)), layer => Option.unless(whole(layer))(spans), RopePairing.Adjacent)(layer => observe(layer, () => states()))
    afterLayers(patches.x, n, width, patches.x)

    backend.write(patches.joined, merged(states(), cells, prepared.columns, rows), rows * group * width)
    project(rows)

  /** Puts two by two patches in one row, with the four values of a channel next to each other. */
  private def merged(states: Array[Float], cells: Seq[Cell], columns: Int, rows: Int): Array[Float] =
    val beside = new Array[Float](Sizes.elements(rows, group, width))
    for (at, i) <- cells.zipWithIndex do
      val row  = at.row / merge * columns + at.column / merge
      val part = at.row % merge * merge + at.column % merge
      loop(width)(c => beside((row * width + c) * group + part) = states(i * width + c))
    beside

  private def project(rows: Int): Array[Float] =
    import patches.{joined, intermediate, projected}
    first(joined, rows, intermediate)
    backend.activate(intermediate, rows * middle, Activation.GeluErf)
    second(intermediate, rows, joined)
    backend.activate(joined, rows * projector(1).rows, Activation.GeluErf)
    third(joined, rows, projected)
    val out = new Array[Float](Sizes.elements(rows, dim))
    backend.read(projected, 0, out)
    // The language model's own embeddings are brought to unit size too before its first layer.
    loop(rows)(row => unitRms(out, row * dim, dim, MuseVisionEncoder.RowEps))
    out

object MuseVisionEncoder:
  private val RotaryBase = 10000.0
  /** Every fourth layer, and the last layer, has no windows. */
  private val WholeEvery = 4
  /** The epsilon of the norm on finished rows, taken from the language model. */
  private val RowEps = 1e-5f

  /** How much one entry of a table contributes to one position. */
  private[vision] final case class Share(entry: Int, share: Float)

  /** Takes a table with `side` entries along one side. For each of `size` positions along that
    * side, returns the entries that the position lies between, and the share of each.
    */
  private[vision] def shares(size: Int, side: Int): IndexedSeq[Seq[Share]] =
    (0 until size).map { at =>
      val exact = (at + 0.5f) * side / size - 0.5f
      val low   = Math.floor(exact).toInt
      Seq(Share(low, 1 - (exact - low)), Share(low + 1, exact - low)).filter(s => s.entry >= 0 && s.entry < side && s.share > 0)
    }
