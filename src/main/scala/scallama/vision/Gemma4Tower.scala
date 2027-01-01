package scallama.vision

import scallama.Sizes
import scallama.{loop, sumOf}
import scallama.backend.{Activation, AxisPositions, Backend, Clamped, RopePairing, Span, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.Reading

/** The image input of Gemma 4 models that have a separate vision tower. It is a vision
  * transformer in Gemma's own style over patches of 16 pixels. Its layers normalize by root
  * mean square before and after each part, rotate queries and keys by the column and the row
  * of a patch, and clamp the values that go into and come out of every projection. Three by
  * three patches are then averaged into one input row of the language model. The language
  * model reads the rows of an image in order, like text.
  *
  * @param tokenLimit the most rows an image may take. The model's own limit applies if it is
  *                   lower.
  */
final class Gemma4Tower(val file: GgufFile, tokenLimit: Int = Int.MaxValue) extends ImageInput:
  require(file.get[String]("clip.vision.projector_type").contains(Gemma4Tower.Kind), "not a Gemma 4 vision tower")

  val patch: Int     = ImageInput.positive(file[Int]("clip.vision.patch_size"), "clip.vision.patch_size")
  val merge: Int     = ImageInput.positive(file.get[Int]("clip.vision.projector.scale_factor").getOrElse(Gemma4Vision.DefaultScale), "clip.vision.projector.scale_factor")
  val cell: Int      = ImageInput.product(patch, merge, "clip.vision.projector.scale_factor")
  private val rotary = ImageInput.RotaryDimensions(file)
  export rotary.{headDim, heads, layers, width}
  val dim: Int       = ImageInput.positive(file, "clip.vision.projection_dim")
  val normEps: Float = file.get[Float]("clip.vision.attention.layer_norm_epsilon").getOrElse(Gemma4Vision.DefaultNormEps)
  val maxTokens: Int = Math.min(Gemma4Vision.MostTokens, tokenLimit)
  val minTokens: Int = Math.min(Gemma4Vision.LeastTokens, maxTokens)

  val mean: IArray[Float] = ImageInput.perChannel(file, "clip.vision.image_mean", 0f)
  val std: IArray[Float]  = ImageInput.perChannel(file, "clip.vision.image_std", 1f)
  // The encoder brings its pixels to [-1, 1] after this normalization. A file that already
  // normalizes them would have the normalization applied twice.
  require(mean.forall(_ == 0f) && std.forall(_ == 1f),
    "the Gemma 4 image encoder normalizes its own pixels, so clip.vision.image_mean must be 0 and clip.vision.image_std 1: other values would be applied twice")

  val reading: Reading = Reading.InOrder
  def encoder(backend: Backend): ImageEncoder = Gemma4TowerEncoder(this, backend)

  def targetSize(width: Int, height: Int): Size = Gemma4Vision.targetSize(width, height, cell, minTokens, maxTokens)
  override def frameFloor: Int                  = minTokens

object Gemma4Tower:
  val Kind = "gemma4v"

  /** The frequencies of the rotary positions in the encoder fall from 1 to about 1 divided by this
    * value over the pairs of one axis.
    */
  private[vision] val RotaryBase = 100.0

/** Runs the encoder on `backend`. */
final class Gemma4TowerEncoder(val model: Gemma4Tower, val backend: Backend) extends ImageEncoder:
  import model.{dim, file, headDim, heads, merge, normEps as eps, patch, width}
  import backend.Weight

  private val weights    = WeightLoader[backend.type](backend, file)
  private val group      = Math.multiplyExact(merge, merge)
  private val maxCells   = Math.multiplyExact(model.maxTokens, group)
  private val patchElems = scallama.Sizes.rgbSize(patch, patch)
  private val hidden     = file.tensor("v.blk.0.ffn_up.weight").rows

  // Queries and keys rotate in pairs. In the first half of a head, each pair is made of a
  // component and the component a quarter of the head further on. The pair rotates by the
  // column of a patch. The second half works the same way, but rotates by the row of a patch.
  // The second and third quarter of every head are exchanged, in the projections and in the
  // gains of the norms alike. Then each pair is made of a component and the component half a
  // head further on, which is a layout the backend rotates. Attention computes the same result.
  private val quarter = headDim / 4
  private def moved(n: Int): Int = if n / quarter == 1 then n + quarter else if n / quarter == 2 then n - quarter else n
  private val frequencies = Array.tabulate(headDim / 2)(pair => Math.pow(Gemma4Tower.RotaryBase, -(pair % quarter).toDouble / quarter))
  private val axes        = Array.tabulate(headDim / 2)(pair => if pair < quarter then 0 else 1)

  // Room for the rows a clamped projection is given.
  private val bounded = backend.allocRows(maxCells, Math.max(hidden, patchElems))

  /** A projection of the encoder, clamped where the file has bounds. `exchanged` is true if
    * its rows are queries or keys, whose components change places (see above).
    */
  private def clamped(name: String, exchanged: Boolean = false): Clamped[backend.type] =
    val tensor = file.tensor(s"$name.weight")
    val weight: Weight =
      if !exchanged then weights.half(tensor, 0, tensor.rows)
      else
        val (values, cols) = (Dequant.all(tensor), tensor.cols)
        val placed         = new Array[Float](values.length)
        loop(tensor.rows)(row => System.arraycopy(values, (row / headDim * headDim + moved(row % headDim)) * cols, placed, row * cols, cols))
        weights.matrix(tensor.name, IArray(tensor.rows, cols), placed)
    Clamped[backend.type](backend, file, name)(weight, tensor.rows, bounded)

  private def gain(name: String): Weight = weights.vector(name)

  /** The gain of a norm over a head, in the exchanged order of its components. */
  private def headGain(name: String): Weight =
    val values = Dequant.all(file.tensor(name))
    weights.vector(Array.tabulate(headDim)(n => values(moved(n))))

  private final class Layer(i: Int):
    private def name(part: String) = s"v.blk.$i.$part"
    val (q, k, v, out)     = (clamped(name("attn_q"), exchanged = true), clamped(name("attn_k"), exchanged = true), clamped(name("attn_v")), clamped(name("attn_out")))
    val (qNorm, kNorm)     = (headGain(name("attn_q_norm.weight")), headGain(name("attn_k_norm.weight")))
    val (before, after)    = (gain(name("ln1.weight")), gain(name("attn_post_norm.weight")))
    val (up, gate, down)   = (clamped(name("ffn_up")), clamped(name("ffn_gate")), clamped(name("ffn_down")))
    val (ffnBefore, ffnAfter) = (gain(name("ln2.weight")), gain(name("ffn_post_norm.weight")))

  private val blocks     = IArray.tabulate(model.layers)(Layer(_))
  // The kernel of the patch embedding as a matrix over the pixels of a patch.
  private val embed      = weights.matrix("v.patch_embd", IArray(width, patchElems), Dequant.all(file.tensor("v.patch_embd.weight")))
  private val project    = weights.half("mm.input_projection.weight")
  private val unitGain   = weights.ones(headDim)
  private val positions  = file.tensor("v.position_embd.weight")
  private val tableSize  = positions.shape(1)
  private val standardization = (file.tensorOpt("v.std_bias"), file.tensorOpt("v.std_scale")) match
    case (None, None) => None
    case (Some(bias), Some(scale)) =>
      require(bias.elems == width && scale.elems == width, s"v.std_bias and v.std_scale must each have $width entries")
      Some((Dequant.all(bias), Dequant.all(scale)))
    case _ => throw IllegalArgumentException("Gemma 4 patch standardization requires both v.std_bias and v.std_scale")

  private val x       = backend.allocRows(maxCells, width)
  private val h       = backend.allocRows(maxCells, Math.max(width, patchElems))
  private val q       = backend.allocRows(maxCells, width)
  private val k       = backend.allocRows(maxCells, width)
  private val v       = backend.allocRows(maxCells, width)
  private val wide    = backend.allocRows(maxCells, hidden)
  private val gated   = backend.allocRows(maxCells, hidden)
  private val result  = backend.allocRows(model.maxTokens, dim)
  private val cache   = backend.kvCache(maxCells, Seq(width))

  /** The learned position of a column (table 0) or a row (table 1). */
  private def learned(table: Int, at: Int): Array[Float] =
    val out = new Array[Float](width)
    Dequant.range(positions, (table.toLong * tableSize + at) * width, width, out, 0)
    out

  def encode(prepared: PreparedImage): Array[Float] =
    val rows                = prepared.tokens
    val (columns, gridRows) = (prepared.columns * merge, prepared.rows * merge)
    require(rows <= model.maxTokens && columns <= tableSize && gridRows <= tableSize, s"image of $rows input rows is too large")
    // The patches in the order they are averaged: those of one input row follow each other.
    val cells = for ty <- 0 until prepared.rows; tx <- 0 until prepared.columns; dy <- 0 until merge; dx <- 0 until merge yield Cell(tx * merge + dx, ty * merge + dy)
    val n     = cells.length

    // Pixels from -1 to 1, embedded, with the learned positions of column and row added.
    val pixels = prepared.image.patchPixels(patch, cells, model.mean, model.std)
    loop(pixels.length)(i => pixels(i) = 2f * pixels(i) - 1f)
    backend.write(h, pixels, pixels.length)
    backend.matmul(h, n)(embed -> x)
    val (ofColumn, ofRow) = ((0 until columns).map(learned(0, _)), (0 until gridRows).map(learned(1, _)))
    backend.write(h, Array.tabulate(n * width)(i => ofColumn(cells(i / width).column)(i % width) + ofRow(cells(i / width).row)(i % width)), n * width)
    backend.add(x, h, n * width)

    val span   = Span(0, n, 0, causal = false) // every patch attends to every patch
    val places = AxisPositions(cells.toArray.flatMap(at => Array(at.column, at.row, 0)), axes)
    for b <- blocks do
      backend.rmsNorm(x, b.before, n, width, eps, h)
      b.q(h, n, width, q)
      b.k(h, n, width, k)
      b.v(h, n, width, v)
      backend.attend(
        q, k, v, wide, 0, Seq(backend.Sequence(cache, span, Some(places))), heads, heads, headDim,
        frequencies, RopePairing.SplitHalf, Some(b.qNorm), Some(b.kNorm), Some(unitGain), eps, 1f, Int.MaxValue,
      )
      b.out(wide, n, width, h)
      backend.residual(x, h, n, width, Some(b.after), eps)
      backend.rmsNorm(x, b.ffnBefore, n, width, eps, h)
      b.up(h, n, width, wide)
      b.gate(h, n, width, gated)
      backend.gated(gated, wide, n * hidden, Activation.Gelu)
      b.down(gated, n, hidden, h)
      backend.residual(x, h, n, width, Some(b.ffnAfter), eps)

    // The patches of an input row averaged, scaled by the root of the width and normalized.
    val states = new Array[Float](Sizes.elements(n, width))
    backend.read(x, 0, states)
    val pooled = new Array[Float](Sizes.elements(rows, width))
    loop(rows)(row => pool(states, row, pooled))
    backend.write(h, pooled, rows * width)
    backend.matmul(h, rows)(project -> result)
    backend.readArray(result, 0, rows * dim)

  /** Average and scale the patches, then apply the projector's optional standardization.
    * Last, normalize the row to root mean square 1.
    */
  private def pool(states: Array[Float], row: Int, pooled: Array[Float]): Unit =
    val scale = Math.sqrt(width) / group
    loop(width)(d => pooled(row * width + d) = (sumOf(group)(p => states((row * group + p) * width + d).toDouble) * scale).toFloat)
    standardization.foreach { (bias, gain) =>
      loop(width) { d =>
        val at = row * width + d
        pooled(at) = (pooled(at) - bias(d)) * gain(d)
      }
    }
    val square = sumOf(width)(d => pooled(row * width + d).toDouble * pooled(row * width + d)) / width
    val unit   = 1.0 / Math.sqrt(square + eps)
    loop(width)(d => pooled(row * width + d) = (pooled(row * width + d) * unit).toFloat)
