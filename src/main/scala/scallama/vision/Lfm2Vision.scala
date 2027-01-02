package scallama.vision

import scallama.Sizes
import scallama.backend.{Activation, Backend}
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.{Reading, SourceId}

/** The image input of D1 Omni, which is LFM2-VL's. It is a vision transformer over patches
  * of 16 pixels with learned positions. The states of two by two patches are put side by
  * side and projected into one input row of the language model. A small picture is read as
  * it is. A large one is stretched onto a grid of square tiles, each read on its own, and
  * then followed by the whole picture made small.
  *
  * The sizes are chosen as llama.cpp and the model's own processor choose them (MIT License;
  * see NOTICE).
  */
final class Lfm2Vision(val file: GgufFile) extends ImageInput:
  require(file.get[String]("clip.vision.projector_type").contains(Lfm2Vision.Kind), "not the image encoder of D1 Omni")
  import Lfm2Vision.*

  val patch: Int     = ImageInput.positive(file[Int]("clip.vision.patch_size"), "clip.vision.patch_size")
  val merge: Int     = ImageInput.positive(file.get[Int]("clip.vision.projector.scale_factor").getOrElse(2), "clip.vision.projector.scale_factor")
  val cell: Int      = ImageInput.product(patch, merge, "clip.vision.projector.scale_factor")
  val width: Int     = file[Int]("clip.vision.embedding_length")
  val heads: Int     = file[Int]("clip.vision.attention.head_count")
  val layers: Int    = file[Int]("clip.vision.block_count")
  val dim: Int       = file.tensor("mm.2.weight").rows
  val normEps: Float = file.get[Float]("clip.vision.attention.layer_norm_epsilon").getOrElse(1e-6f)
  val tile: Int      = file.get[Int]("clip.vision.preproc_tile_size").getOrElse(512)
  val tiles: Range   = file.get[Int]("clip.vision.preproc_min_tiles").getOrElse(2) to file.get[Int]("clip.vision.preproc_max_tiles").getOrElse(10)
  private val tileRows =
    if tiles.end <= 1 then 0
    else
      require(tiles.start >= 1 && tiles.start <= tiles.end,
        s"clip.vision.preproc_min_tiles (${tiles.start}) must be between 1 and clip.vision.preproc_max_tiles (${tiles.end})")
      val across = ImageInput.positive(tile, "clip.vision.preproc_tile_size") / cell
      require(tile % cell == 0, s"clip.vision.preproc_tile_size ($tile) is not whole ${cell}-pixel cells")
      val rows = ImageInput.sourceRows(across, across, "clip.vision.preproc_tile_size")
      require(tiles.end.toLong * rows + MostWhole <= SourceId.MaxRows,
        s"clip.vision.preproc_max_tiles (${tiles.end}) tiles of $rows rows plus the $MostWhole-row overview exceed one source's ${SourceId.MaxRows} rows")
      rows

  /** Input rows of a picture or a tile, at least and at most. */
  val (minTokens, maxTokens) = (64, Math.max(MostWhole, tileRows))

  val mean: IArray[Float] = ImageInput.perChannel(file, "clip.vision.image_mean", Image.HalfRange)
  val std: IArray[Float]  = ImageInput.perChannel(file, "clip.vision.image_std", Image.HalfRange)

  override def filter: Image.Filter =
    if file.get[String]("clip.vision.image_resize_algo").contains("bicubic") then Image.Filter.Bicubic else Image.Filter.Bilinear

  val reading: Reading = Reading.InOrder
  def encoder(backend: Backend): ImageEncoder = Lfm2VisionEncoder(this, backend)

  /** The size of a picture read as a whole: whole cells, within the limits on their number. */
  def targetSize(width: Int, height: Int): Size =
    def cells(length: Double, round: Double => Double) = round(length / cell).toInt * cell
    /** The longer side is cut so that rounding cannot take the number of cells over the
      * limit. An extreme aspect ratio leaves the shorter side at one cell while the longer
      * one grows.
      */
    def bounded(size: Size): Size =
      val (columns, lines) = (size.width / cell, size.height / cell)
      if columns.toLong * lines <= MostWhole then size
      else if columns >= lines then Size(Math.max(1, MostWhole / lines) * cell, size.height)
      else Size(size.width, Math.max(1, MostWhole / columns) * cell)
    val (w, h)   = (width.toDouble, height.toDouble)
    val nearest  = Size(Math.max(cell, cells(w, Math.rint)), Math.max(cell, cells(h, Math.rint)))
    val (lo, hi) = (minTokens.toLong * cell * cell, MostWhole.toLong * cell * cell)
    bounded {
      if nearest.area > hi then
        val shrink = Math.sqrt(h * w / hi)
        Size(Math.max(cell, cells(w / shrink, Math.floor)), Math.max(cell, cells(h / shrink, Math.floor)))
      else if nearest.area < lo then
        val grow = Math.sqrt(lo / (h * w))
        Size(cells(w * grow, Math.ceil), cells(h * grow, Math.ceil))
      else nearest
    }

  /** The grid of tiles a picture of `size` is stretched onto, as columns and rows. There is
    * no grid for a picture that is not much larger than what is read as a whole. Among the
    * grids with an allowed number of tiles, it is the one whose proportions are nearest the
    * picture's. If two are equally near, it is the larger one when the picture would fill
    * half of it.
    */
  def grid(size: Size): Option[Size] =
    def whole(length: Int) = Math.max(patch, Math.rint(length.toDouble / cell).toInt * cell)
    val large = tiles.end > 1 && whole(size.height).toDouble * whole(size.width) > MostWhole.toDouble * cell * cell * Tolerance
    Option.when(large) {
      val grids = (for n <- tiles; w <- 1 to n; h <- 1 to n if tiles.contains(w * h) yield Size(w, h)).distinct.sortBy(_.area)
      val shape = size.width.toDouble / size.height
      grids.tail.foldLeft(grids.head) { (best, next) =>
        val (was, now) = (Math.abs(shape - best.width.toDouble / best.height), Math.abs(shape - next.width.toDouble / next.height))
        if now < was || (now == was && size.area > 0.5 * tile * tile * next.area) then next else best
      }
    }

  /** The pictures the encoder reads for an image of `size`, each given by its size. They are
    * the tiles row by row, then the whole picture. An image that needs no tiles gives only
    * the whole.
    */
  def parts(size: Size): Seq[Size] = grid(size).toSeq.flatMap(g => Seq.fill(g.width * g.height)(Size(tile, tile))) :+ targetSize(size.width, size.height)

  /** An image as it came, with the number of rows its parts make together. */
  override def prepared(image: Image, digest: String, most: Int): PreparedImage =
    PreparedImage(image, parts(Size(image.width, image.height)).map(rowsOf).sum, 1, digest)

object Lfm2Vision:
  val Kind = "d1omni_v"

  /** Most input rows of a picture that is read as a whole. */
  private val MostWhole = 256

  /** How many times larger than `MostWhole` a picture has to be before it is read in tiles. */
  private val Tolerance = 2.0

/** Runs the vision transformer on `backend`, part by part of an image. */
final class Lfm2VisionEncoder(val model: Lfm2Vision, val backend: Backend) extends ImageEncoder:
  import model.{dim, file, merge, patch, width}

  private val group    = Sizes.elements(merge, merge)
  private val maxCells = Sizes.elements(model.maxTokens, group)
  private val vit      = VisionTransformer[backend.type](backend, file, width, model.heads, model.layers, model.normEps, maxCells)
  private val postNorm = vit.Norm("v.post_ln")
  private val (first, second) = (vit.linear("mm.1"), vit.linear("mm.2"))

  // Learned positions for a square of patches; other grids get them interpolated.
  private val table = Dequant.all(file.tensor("v.position_embd.weight"))
  private val side  = Math.round(Math.sqrt(table.length.toDouble / width)).toInt

  private val joined = backend.alloc(Sizes.elements(model.maxTokens, group, width))
  private val middle = backend.alloc(Sizes.elements(model.maxTokens, first.out))
  private val result = backend.alloc(Sizes.elements(model.maxTokens, dim))

  def encode(prepared: PreparedImage): Array[Float] =
    val image = prepared.image
    val whole = model.targetSize(image.width, image.height)
    val tiles = model.grid(Size(image.width, image.height)).toSeq.flatMap { g =>
      // The picture stretched onto the grid, and cut along it.
      val stretched = image.resized(g.width * model.tile, g.height * model.tile, model.filter)
      for row <- 0 until g.height; column <- 0 until g.width yield stretched.cropped(column * model.tile, row * model.tile, model.tile, model.tile)
    }
    (tiles :+ image.resized(whole.width, whole.height, model.filter)).toArray.flatMap(part)

  /** The rows of one picture whose sides are whole cells. */
  private def part(image: Image): Array[Float] =
    val (columns, lines) = (image.width / patch, image.height / patch)
    val cells            = for line <- 0 until lines; column <- 0 until columns yield Cell(column, line)
    val n                = cells.length
    vit.embed(image.patchPixels(patch, cells, model.mean, model.std), n)
    vit.add(positions(columns, lines), n)
    vit.run(n)()
    postNorm(vit.x, n, width, vit.x)

    // Two by two patches side by side, and through the projector.
    val rows = n / group
    vit.mergePatches(columns, lines, merge, joined)
    first(joined, rows, middle)
    backend.activate(middle, rows * first.out, Activation.GeluErf)
    second(middle, rows, result)
    backend.readArray(result, 0, rows * dim)

  /** The learned positions for a grid of `columns × lines` patches. They come from
    * resampling the table's square. Each position is a mean of the entries around it, with
    * weights that form a triangle as wide as the step from one position to the next (and at
    * least one entry).
    */
  private def positions(columns: Int, lines: Int): Array[Float] =
    if columns == side && lines == side then table
    else
      val (across, down) = (Lfm2VisionEncoder.weights(side, columns), Lfm2VisionEncoder.weights(side, lines))
      Array.tabulate(lines * columns * width) { i =>
        val (line, column, d) = (i / (columns * width), i / width % columns, i % width)
        val sum = (for (y, wy) <- down(line); (x, wx) <- across(column) yield table((y * side + x) * width + d) * (wx * wy)).sum
        val all = (for (_, wy) <- down(line); (_, wx) <- across(column) yield wx * wy).sum
        if all > 0f then sum / all else sum
      }

object Lfm2VisionEncoder:
  /** For each of `to` positions along a line of `from` entries, the entries that count for
    * that position and how much each counts. The weights are in single precision, as
    * llama.cpp computes them.
    */
  private def weights(from: Int, to: Int): IndexedSeq[Seq[(Int, Float)]] =
    val scale   = to.toFloat / from
    val support = Math.max(1f, 1f / scale)
    (0 until to).map { place =>
      val at = (place + 0.5f) / scale
      val (low, high) = (Math.max((at - support + 0.5f).toLong, 0L).toInt, Math.min((at + support + 0.5f).toLong, from.toLong).toInt)
      (low until high).map(entry => entry -> Math.max(1f - Math.abs((entry - at + 0.5f) / support), 0f)).filter(_(1) > 0f)
    }
