package scallama.vision

import scallama.backend.{Backend, RopePairing}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{Reading, SourceId}

/** A Pixtral encoder with a normalized patch merger and a two-layer adapter.
  * The projector carries the row break. The decoder supplies the final end token.
  *
  * @param pairing which components of a query and a key rotate together: neighbours in a
  *                projector file, the two halves of a head in an encoder inside a model
  *                file (`PixtralInside`)
  */
final class PixtralVision(val file: GgufFile, tokenLimit: Int = Int.MaxValue, val pairing: RopePairing = RopePairing.Adjacent) extends ImageInput:
  import PixtralVision.*

  private def expect(key: String, value: String): Unit =
    require(file[String](key) == value, s"$key must be $value")

  private def positive(key: String): Int = ImageInput.positive(file, s"clip.vision.$key")
  private def real(key: String): Float =
    val value = file[Float](key)
    require(value.isFinite && value > 0, s"$key must be finite and positive")
    value

  private def channels(key: String, positive: Boolean): IArray[Float] =
    val values = file[IArray[Float]](key)
    require(values.length == 3 && values.forall(v => v.isFinite && (!positive || v > 0)), s"invalid RGB values for $key")
    values

  expect("general.architecture", "clip")
  expect("general.type", "mmproj")
  expect("clip.projector_type", Kind)
  if file.metadata.contains("clip.vision.image_resize_algo") then
    require(file[String]("clip.vision.image_resize_algo") == ResizeAlgorithm, s"clip.vision.image_resize_algo must be $ResizeAlgorithm")
  require(file[Boolean]("clip.has_vision_encoder"), "clip.has_vision_encoder must be true")
  require(file[Boolean]("clip.use_silu"), "clip.use_silu must be true")
  for key <- file.metadata.keysIterator if key.startsWith("clip.") do
    require(Parameters(key), s"unsupported Pixtral parameter $key")

  private val rotary = ImageInput.RotaryDimensions(file)
  export rotary.{headDim, heads, layers, width}
  val hidden = positive("feed_forward_length")
  // The projector's own tensors give its output width. The engine does not trust
  // clip.vision.projection_dim where the two disagree: the published Ministral 3 files say
  // 9216 there.
  val dim    = ImageInput.positive(file.tensor("mm.2.weight").rows, "mm.2.weight")
  val patch  = positive("patch_size")
  val merge  = positive("spatial_merge_size")
  val cell   = ImageInput.product(patch, merge, "clip.vision.spatial_merge_size")
  val eps    = real("clip.vision.attention.layer_norm_epsilon")
  val base   = real("clip.rope.freq_base").toDouble
  private val mean = channels("clip.vision.image_mean", positive = false)
  private val std  = channels("clip.vision.image_std", positive = true)
  private val edge = positive("image_size")
  require(edge % cell == 0, "clip.vision.image_size must contain whole merged cells")
  if file.metadata.contains("clip.vision.preproc_image_size") then
    require(file[Int]("clip.vision.preproc_image_size") == edge, "clip.vision.preproc_image_size must equal clip.vision.image_size")
  private val side = edge / cell
  require(side.toLong * (side + 1L) - 1 <= SourceId.MaxRows, "clip.vision.image_size exceeds the image row limit")

  private val budget = ImageInput.positive(tokenLimit, "--image-tokens")
  val maxTokens: Int = budget.min(side * side)
  val reading: Reading = Reading.InOrder
  override def dispensable: Boolean = true
  def encoder(backend: Backend): ImageEncoder = PixtralEncoder(this, backend)

  private def validate(): Unit =
    def check(name: String, shape: Int*): Unit =
      val t = file.tensor(name)
      require(t.shape.sameElements(shape), s"$name has shape ${t.shape.mkString("×")}, expected ${shape.mkString("×")}")
      val multiplied = shape.length >= 2
      require(t.tpe == GgmlType.F32 || (multiplied && StoredTypes(t.tpe)), s"unsupported $name storage ${t.tpe}")
    val group = ImageInput.product(merge, merge, "clip.vision.spatial_merge_size")
    val patches = ImageInput.product(maxTokens, group, "clip.vision.spatial_merge_size")
    val pixels = ImageInput.product(patch, patch, "clip.vision.patch_size")
    ImageInput.product(patches, ImageInput.product(pixels, 3, "clip.vision.patch_size"), "clip.vision.patch_size")
    ImageInput.product(patches, width, "clip.vision.embedding_length")
    ImageInput.product(side * (side + 1) - 1, dim, "clip.vision.projection_dim")
    check("v.patch_embd.weight", width, 3, patch, patch)
    check("v.pre_ln.weight", width)
    check("mm.input_norm.weight", width)
    check("mm.patch_merger.weight", width, width * group)
    check("mm.1.weight", dim, width)
    check("mm.2.weight", dim, dim)
    check(Break, dim)
    val parts = Map(
      "ln1" -> Seq(width), "ln2" -> Seq(width),
      "attn_q" -> Seq(width, width), "attn_k" -> Seq(width, width),
      "attn_v" -> Seq(width, width), "attn_out" -> Seq(width, width),
      "ffn_up" -> Seq(hidden, width), "ffn_gate" -> Seq(hidden, width), "ffn_down" -> Seq(width, hidden),
    )
    for i <- 0 until layers; (part, shape) <- parts do check(s"v.blk.$i.$part.weight", shape*)
    if file.tensors.size != Global.size + layers * parts.size then
      val names = Global ++ (for i <- 0 until layers; part <- parts.keys yield s"v.blk.$i.$part.weight")
      for name <- file.tensors.keysIterator do require(names(name), s"unsupported Pixtral tensor $name")
  validate()

  override def rowsOf(size: Size): Int = super.rowsOf(size) + size.height / cell - 1

  /** Scales the picture down to fit `image_size` before rounding up to whole cells. If the
    * token budget also binds, it tries successively shorter long edges. The row count includes
    * one separator between rows.
    */
  private def grid(w: Int, h: Int, limit: Int): Size =
    val ratio = Math.max(1.0, w.max(h).toDouble / edge)
    def fitted(n: Int) = Math.rint(n / ratio).toInt.max(1)
    val (x, y) = (fitted(w), fitted(h))
    val longest = x.max(y)
    val cells = Math.ceilDiv(longest, cell)
    val full = Size(Math.ceilDiv(x, cell) * cell, Math.ceilDiv(y, cell) * cell)
    if rowsOf(full) <= limit then full
    else
      def scaled(n: Int, count: Int) = Math.round(n.toDouble * count / longest).toInt.max(1) * cell
      (cells to 1 by -1).iterator.map(c => Size(scaled(x, c), scaled(y, c))).find(rowsOf(_) <= limit).get

  def targetSize(width: Int, height: Int): Size = grid(width, height, budget)

  // The decoded pixels are preserved until the tower runs. A resized image stored as 8-bit
  // values would round the interpolated values before normalization.
  override def preparationBytes(source: Size): Long = 0L
  override def prepared(image: Image, digest: String, most: Int): PreparedImage =
    val size = grid(image.width, image.height, budget.min(most.max(1)))
    PreparedImage(image, size.width / cell, size.height / cell, digest, breaks = true)

  private[vision] def pixels(input: PreparedImage): Array[Float] =
    PixtralPixels(input.image, input.columns * merge, input.rows * merge, patch, mean, std)

object PixtralVision:
  val Kind = "pixtral"
  val Break = "v.token_embd.img_break"
  val CellToken  = "[IMG]"
  val BreakToken = "[IMG_BREAK]"
  val EndToken   = "[IMG_END]"

  private val ResizeAlgorithm = "bicubic_opencv"
  // The backends can multiply or decode these formats. F32 is the reference, and the stored
  // formats are the ones with a matrix product. The files of the Ollama store use Q4_K and
  // Q6_K for the values.
  private val StoredTypes = Set(GgmlType.F16, GgmlType.BF16, GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q6_K)

  private val Global = Set("v.patch_embd.weight", "v.pre_ln.weight", "mm.input_norm.weight",
    "mm.patch_merger.weight", "mm.1.weight", "mm.2.weight", Break)
  private val Parameters = Set("clip.projector_type", "clip.has_vision_encoder", "clip.use_silu", "clip.rope.freq_base") ++
    Set("projection_dim", "image_size", "patch_size", "embedding_length", "feed_forward_length", "block_count",
      "attention.head_count", "image_mean", "image_std", "attention.layer_norm_epsilon", "preproc_image_size",
      "image_resize_algo", "spatial_merge_size").map("clip.vision." + _)
