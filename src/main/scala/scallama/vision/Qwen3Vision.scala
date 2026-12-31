package scallama.vision

import scallama.model.{Reading, SourceId}
import scallama.backend.{Activation, AxisPositions, Backend, KvLayout}
import scallama.gguf.{Dequant, GgufFile}

/** The image input of Qwen3-VL. It is a vision transformer over patches of 16 pixels. Each
  * square of two by two patches is merged into one input row of the language model. The states after some of its
  * layers are merged the same way and also handed over ("deepstack"). The language model adds
  * them to its own state after its first layers.
  *
  * Qwen3.5 has the same encoder inside its model file, under other names and without the
  * states of inner layers (`inFile`).
  *
  * @param tokenLimit the most input rows an image may take
  * @param tokenFloor the fewest input rows; smaller pictures are enlarged
  * @param inFile     for an encoder stored in a model file, the architecture under which its
  *                   settings are filed
  */
final class Qwen3Vision(val file: GgufFile, tokenLimit: Int = Int.MaxValue, tokenFloor: Int = 8, inFile: Option[String] = None) extends ImageInput:
  require(inFile.isDefined || file.get[String]("clip.projector_type").contains(Qwen3Vision.Kind), "not a Qwen3-VL image projector")

  private val keys = inFile.fold("clip.vision")(_ + ".vision")

  /** The name this file gives to a tensor that a separate encoder file calls `name`. */
  val named: String => String =
    if inFile.isEmpty then identity
    else name => Qwen3Vision.InFileNames.foldLeft(name)((n, pair) => n.replace(pair(0), pair(1)))

  val patch: Int       = ImageInput.positive(file[Int](s"$keys.patch_size"), s"$keys.patch_size")
  val merge: Int       = ImageInput.positive(file.get[Int](s"$keys.spatial_merge_size").getOrElse(2), s"$keys.spatial_merge_size")
  val cell: Int        = ImageInput.product(patch, merge, s"$keys.spatial_merge_size")
  private val rotary   = ImageInput.RotaryDimensions(file, keys)
  export rotary.{heads, layers, width}
  val dim: Int         = ImageInput.positive(file.get[Int](s"$keys.projection_dim").getOrElse(file.tensor(named("mm.2.weight")).rows), s"$keys.projection_dim")
  val normEps: Float   = file.get[Float](s"$keys.attention.layer_norm_epsilon").getOrElse(1e-6f)
  val maxTokens: Int   = Math.min(SourceId.MaxRows, tokenLimit)
  val minTokens: Int   = Math.clamp(tokenFloor, 1, maxTokens)
  /** The layers whose state is handed to the language model besides the final one. These are
    * the layers the file has a merger for.
    */
  val deepstack: IArray[Int] = IArray.from((0 until layers).filter(i => file.tensorOpt(s"v.deepstack.$i.fc1.weight").isDefined))

  val mean: IArray[Float] = ImageInput.perChannel(file, s"$keys.image_mean", Image.HalfRange)
  val std: IArray[Float]  = ImageInput.perChannel(file, s"$keys.image_std", Image.HalfRange)

  val reading: Reading = Reading.InOrder
  def encoder(backend: Backend): ImageEncoder = Qwen3VisionEncoder(this, backend)
  override def stagesWeights: Boolean = true

  /** Rounds both sides to the nearest multiple of a cell (a half goes to the even multiple),
    * then scales them into the limits on the number of cells while keeping the proportions.
    */
  def targetSize(width: Int, height: Int): Size = Qwen3Vision.targetSize(width, height, cell, minTokens, maxTokens)

  override def video: VideoReading =
    if VisionTransformer.packedFrames(file.tensor(named("v.patch_embd.weight"))) || file.tensorOpt(named("v.patch_embd.weight.1")).isDefined
    then VideoReading.Pairs(Qwen3Vision.MostFrames)
    else VideoReading.Stills
  override def frameSize(frames: Int, size: Size): Size = Qwen3Vision.frameSize(frames, size, cell, maxTokens).getOrElse(targetSize(size.width, size.height))

object Qwen3Vision:
  val Kind = "qwen3vl_merger"

  /** Maps the parts of the names in a separate encoder file to the names an encoder has inside
    * a model file. The pairs are applied in order.
    */
  private val InFileNames = Seq(
    "v.patch_embd" -> "v.patch_embed", "v.position_embd" -> "v.pos_embed", "v.post_ln" -> "v.merger.norm",
    "mm.0" -> "v.merger.linear_fc1", "mm.2" -> "v.merger.linear_fc2",
    ".ln1" -> ".norm1", ".ln2" -> ".norm2", ".ffn_up" -> ".mlp.linear_fc1", ".ffn_down" -> ".mlp.linear_fc2",
  )

  /** The encoder inside the model file `file` of architecture `architecture`, if it has one. */
  def inside(file: GgufFile, architecture: String, tokenLimit: Int, tokenFloor: Int): Option[Qwen3Vision] =
    Option.when(file.get[Int](s"$architecture.vision.block_count").isDefined && file.tensorOpt("v.merger.linear_fc1.weight").isDefined) {
      Qwen3Vision(file, tokenLimit, tokenFloor, inFile = Some(architecture))
    }

  /** The most frames of a video that are looked at. */
  val MostFrames = 768

  /** The fewest and most pixels of all frames of a video together. The more frames there are,
    * the smaller each frame is made.
    */
  private val FewestVideoPixels = 4096L
  private val MostVideoPixels   = 25165824L

  /** The size that the frames of a video with `frames` frames are resized to, as llama.cpp and
    * the models' own processors choose it. Sizes are whole cells, and all frames together stay
    * within the limits on pixels. Returns None if a frame would then exceed `maxTokens` cells.
    */
  def frameSize(frames: Int, size: Size, cell: Int, maxTokens: Int): Option[Size] =
    // Sides shorter than a cell are enlarged first.
    val grow   = if size.height < cell || size.width < cell then Math.max(cell.toDouble / size.height, cell.toDouble / size.width) else 1.0
    val (h, w) = if grow > 1.0 then ((size.height * grow).toInt.toDouble, (size.width * grow).toInt.toDouble) else (size.height.toDouble, size.width.toDouble)
    val pairs  = Math.rint(frames / 2.0).toLong * 2
    def cells(length: Double, round: Double => Double): Int = round(length / cell).toInt * cell
    val nearest = Size(cells(w, Math.rint), cells(h, Math.rint))
    val chosen =
      if pairs * nearest.area > MostVideoPixels then
        val shrink = Math.sqrt(frames * h * w / MostVideoPixels)
        Size(cells(w / shrink, Math.floor), cells(h / shrink, Math.floor))
      else if pairs * nearest.area < FewestVideoPixels then
        val enlarge = Math.sqrt(FewestVideoPixels / (frames * h * w))
        Size(cells(w * enlarge, Math.ceil), cells(h * enlarge, Math.ceil))
      else nearest
    val whole = Size(Math.max(cell, chosen.width), Math.max(cell, chosen.height))
    Option.when(whole.area / (cell.toLong * cell) <= maxTokens)(whole)

  /** The size an image is resized to when it is read in cells of side `cell`. Both sides are
    * rounded to the nearest multiple of a cell, then scaled into the limits on the number of cells.
    */
  def targetSize(width: Int, height: Int, cell: Int, minTokens: Int, maxTokens: Int): Size =
    val (lo, hi) = (minTokens.toLong * cell * cell, maxTokens.toLong * cell * cell)
    val (w, h)   = (width.toDouble, height.toDouble)
    /** A length in whole cells, at least one. */
    def cells(length: Double, round: Double => Double): Int = Math.max(cell, round(length / cell).toInt * cell)
    val nearest = Size(cells(w, Math.rint), cells(h, Math.rint))
    val scaled =
      if nearest.area > hi then
        val shrink = Math.sqrt(h * w / hi)
        Size(cells(w / shrink, Math.floor), cells(h / shrink, Math.floor))
      else if nearest.area < lo then
        val grow = Math.sqrt(lo / (h * w))
        Size(cells(w * grow, Math.ceil), cells(h * grow, Math.ceil))
      else nearest
    // Rounding up to the lower limit must not pass the upper one, so the longer side is reduced.
    Iterator.iterate(scaled)(s => if s.width >= s.height then s.copy(width = s.width - cell) else s.copy(height = s.height - cell))
      .find(s => s.area <= hi || (s.width <= cell && s.height <= cell)).getOrElse(scaled)

/** Runs the vision transformer on `backend`. */
final class Qwen3VisionEncoder(val model: Qwen3Vision, val backend: Backend) extends ImageEncoder:
  import model.{dim, file, merge, patch, width}

  private val group   = Math.multiplyExact(merge, merge) // patches per input row of the language model
  private val merged  = Math.multiplyExact(width, group)
  private val maxRows = model.maxTokens
  private def patchCount(rows: Int): Int = Math.multiplyExact(rows, group)
  private val vit     = VisionTransformer[backend.type](backend, file, width, model.heads, model.layers, model.normEps, patchCount(maxRows), model.named, perImage = true)
  import vit.{Linear, Norm}

  /** Two matrix products with an activation between them, from the states of four patches to
    * the model's width. The mergers of inner layers normalize first.
    */
  private final class Merger(norm: Option[Norm], val first: Linear, second: Linear):
    def apply(patches: vit.Patches, rows: Int): Array[Float] =
      import patches.{joined, intermediate, projected}
      val in = patches.x
      val from = norm.fold(in) { normalize =>
        normalize(in, rows, merged, joined)
        joined
      }
      first(from, rows, intermediate)
      backend.activate(intermediate, rows * first.out, Activation.Gelu)
      second(intermediate, rows, projected)
      backend.readArray(projected, 0, rows * dim)

  private val deep      = model.deepstack.map(i => i -> Merger(Some(Norm(s"v.deepstack.$i.norm")), vit.linear(s"v.deepstack.$i.fc1"), vit.linear(s"v.deepstack.$i.fc2"))).toMap
  private val merger    = Merger(None, vit.linear("mm.0"), vit.linear("mm.2"))
  private val postNorm  = Norm("v.post_ln")
  private val positions = Dequant.all(vit.tensor("v.position_embd.weight"))
  private val tableSide = Math.round(Math.sqrt(positions.length.toDouble / width)).toInt

  // Rotary positions inside the encoder. The first half of the pairs rotates by the row of a
  // patch, and the second half by its column. Each half has its own run of frequencies.
  private val pairs       = vit.headDim / 2
  private val frequencies = Array.tabulate(pairs)(i => Math.pow(10000.0, -(i % (pairs / 2)).toDouble / (pairs / 2)))
  private val axes        = Array.tabulate(pairs)(i => if i < pairs / 2 then 0 else 1)

  private val hidden = (merger +: deep.values.toSeq).map(_.first.out).max

  private def layout(rows: Int): KvLayout = KvLayout.dense(patchCount(rows), Seq(width))

  private def workspace(rows: Int, take: Int => backend.Buf, cache: backend.KvCache): vit.Patches =
    vit.Patches(patchCount(rows), take, cache, Math.ceilDiv(hidden, group), Math.ceilDiv(dim, group))

  // A staged tower shares a card with the expert pool. Its workspace is left for
  // text between images. A resident tower keeps its buffers across frames.
  private val held = Option.unless(vit.temporary)(workspace(maxRows, backend.alloc, backend.kvCache(layout(maxRows))))

  /** The learned position of a grid cell. The table is stored for a square of `tableSide`, and
    * a position is interpolated between its four nearest entries, with the corners on the corners.
    */
  private def learned(column: Int, row: Int, columns: Int, rows: Int): Array[Float] =
    /** The two table entries around `at` of `size`, and how far towards the second. */
    def around(at: Int, size: Int): (Int, Int, Float) =
      val exact = if size == 1 then 0.0 else at.toDouble * (tableSide - 1) / (size - 1)
      val low   = Math.min(tableSide - 1, Math.floor(exact).toInt)
      (low, Math.min(tableSide - 1, low + 1), (exact - low).toFloat)
    val (x0, x1, fx) = around(column, columns)
    val (y0, y1, fy) = around(row, rows)
    Array.tabulate(width) { d =>
      def entry(y: Int, x: Int) = positions((y * tableSide + x) * width + d)
      (1 - fy) * ((1 - fx) * entry(y0, x0) + fx * entry(y0, x1)) + fy * ((1 - fx) * entry(y1, x0) + fx * entry(y1, x1))
    }

  def encode(prepared: PreparedImage): Array[Float] =
    val rows = prepared.tokens
    require(rows <= maxRows, s"image of $rows input rows exceeds the limit of $maxRows")
    held match
      case Some(patches) => encode(prepared, patches)
      case None => backend.imagePass(layout(rows)) { (take, cache) =>
        encode(prepared, workspace(rows, take, cache))
      }

  private def encode(prepared: PreparedImage, patches: vit.Patches): Array[Float] =
    val rows = prepared.tokens
    val (columns, gridRows) = (prepared.columns * merge, prepared.rows * merge)
    // The patches in the order they are merged: those of one input row follow each other.
    val cells = for ty <- 0 until prepared.rows; tx <- 0 until prepared.columns; dy <- 0 until merge; dx <- 0 until merge yield Cell(tx * merge + dx, ty * merge + dy)
    val n     = cells.length

    def pixels(frame: Image) = frame.patchPixels(patch, cells, model.mean, model.std)
    prepared.later.fold(patches.embed(pixels(prepared.image), n))(later => patches.embed(pixels(prepared.image), pixels(later), n))
    patches.add(cells.toArray.flatMap(at => learned(at.column, at.row, columns, gridRows)), n)

    val places = AxisPositions(cells.toArray.flatMap(at => Array(at.row, at.column, 0)), axes)
    val deeper = Seq.newBuilder[Array[Float]]
    patches.run(n, Some((places, frequencies)))(layer => deep.get(layer).foreach(merge => deeper += merge(patches, rows)))

    postNorm(patches.x, n, width, patches.x)
    val parts = merger(patches, rows) +: deeper.result()
    // One row per cell: the final state, then the deeper ones.
    val stride = Math.multiplyExact(dim, parts.length)
    Array.tabulate(Math.multiplyExact(rows, stride))(i => parts(i / dim % parts.length)(i / stride * dim + i % dim))
