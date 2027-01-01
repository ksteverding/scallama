package scallama.vision

import scallama.Sizes
import scallama.{loop, sumOf}
import scallama.backend.{Activation, AxisPositions, Backend, RopePairing, Span, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.{Reading, SourceId}

/** The image input of LFM3-VL. It is an encoder over patches of 16 pixels. Its layers take
  * turns between attention among all patches and a gated convolution over the three by three
  * patches around each patch. In attention, queries and keys rotate by row and column. Two
  * by two patches are then put side by side and projected into one input row of the language
  * model, which reads the rows of an image in order.
  *
  * @param tokenLimit the most input rows an image may take
  */
final class Lfm3Vision(val file: GgufFile, tokenLimit: Int = Int.MaxValue) extends ImageInput:
  require(file.get[String]("clip.vision.projector_type").contains(Lfm3Vision.Kind), "not the image encoder of LFM3")

  val patch: Int     = ImageInput.positive(file[Int]("clip.vision.patch_size"), "clip.vision.patch_size")
  val merge: Int     = ImageInput.positive(file.get[Int]("clip.vision.spatial_merge_size").getOrElse(2), "clip.vision.spatial_merge_size")
  val cell: Int      = ImageInput.product(patch, merge, "clip.vision.spatial_merge_size")
  private val rotary = ImageInput.RotaryDimensions(file)
  export rotary.{headDim, heads, layers, width}
  private val kvKey  = "clip.vision.attention.head_count_kv"
  val kvHeads: Int   = ImageInput.positive(file.get[Int](kvKey).getOrElse(heads), kvKey)
  require(heads % kvHeads == 0, s"$kvKey is $kvHeads, which does not divide the $heads query heads")
  val dim: Int       = ImageInput.positive(file, "clip.vision.projection_dim")
  val normEps: Float = file.get[Float]("clip.vision.attention.layer_norm_epsilon").getOrElse(1e-5f)
  private val area   = ImageInput.product(cell, cell, "clip.vision.spatial_merge_size")
  val minTokens: Int = Math.max(1, file[Int]("clip.vision.image_min_pixels") / area)
  val maxTokens: Int = Seq(SourceId.MaxRows, file[Int]("clip.vision.image_max_pixels") / area, tokenLimit).min

  val mean: IArray[Float] = ImageInput.perChannel(file, "clip.vision.image_mean", Image.HalfRange)
  val std: IArray[Float]  = ImageInput.perChannel(file, "clip.vision.image_std", Image.HalfRange)

  override def filter: Image.Filter =
    if file.get[String]("clip.vision.image_resize_algo").contains("bilinear") then Image.Filter.Bilinear else Image.Filter.Bicubic

  val reading: Reading = Reading.InOrder
  def encoder(backend: Backend): ImageEncoder = Lfm3VisionEncoder(this, backend)

  def targetSize(width: Int, height: Int): Size = Qwen3Vision.targetSize(width, height, cell, minTokens, maxTokens)

  private[vision] val secondKernel = file.tensorOpt("v.patch_embd.weight.1")
  override def video: VideoReading = if secondKernel.isDefined then VideoReading.Pairs(Qwen3Vision.MostFrames) else VideoReading.Stills
  override def frameSize(frames: Int, size: Size): Size = Qwen3Vision.frameSize(frames, size, cell, maxTokens).getOrElse(targetSize(size.width, size.height))

object Lfm3Vision:
  val Kind = "lfm3vl"

  /** The frequencies of the rotary positions in the encoder fall from 1 to 1 divided by this value. */
  private[vision] val RotaryBase = 1e6

/** Runs the encoder on `backend`. */
final class Lfm3VisionEncoder(val model: Lfm3Vision, val backend: Backend) extends ImageEncoder:
  import model.{dim, file, headDim, heads, kvHeads, merge, normEps as eps, patch, width}
  import backend.{Buf, Weight}

  private val weights    = WeightLoader[backend.type](backend, file)
  private val group      = Math.multiplyExact(merge, merge)
  private val maxCells   = Math.multiplyExact(model.maxTokens, group)
  private val patchElems = scallama.Sizes.rgbSize(patch, patch)
  private val hidden     = file.tensor("v.blk.0.ffn_up.weight").rows

  private def matrix(name: String): Weight = weights.half(s"$name.weight")
  private def gain(name: String): Weight   = weights.vector(s"$name.weight")

  /** What lets the patches see each other in a layer. */
  private enum Mixer:
    case Attention(q: Weight, k: Weight, v: Weight, out: Weight, qNorm: Weight, kNorm: Weight)
    /** `in` gives three vectors. The product of the first and the third is convolved over the
      * grid, then multiplied by the second, and then projected by `out`.
      */
    case Convolution(in: Weight, taps: Weight, out: Weight)

  private final class Layer(i: Int):
    private def name(part: String) = s"v.blk.$i.$part"
    val mixer: Mixer = file.tensorOpt(name("conv2d_in_proj.weight")) match
      case Some(_) =>
        val taps = file.tensor(name("conv2d_spatial.weight"))
        Mixer.Convolution(matrix(name("conv2d_in_proj")), weights.matrix(taps.name, IArray(width, 9), Dequant.all(taps)), matrix(name("conv2d_out_proj")))
      case None =>
        Mixer.Attention(matrix(name("attn_q")), matrix(name("attn_k")), matrix(name("attn_v")), matrix(name("attn_out")), gain(name("attn_q_norm")), gain(name("attn_k_norm")))
    val (before, ffnBefore) = (gain(name("ln1")), gain(name("ln2")))
    val (up, gate, down)    = (matrix(name("ffn_up")), matrix(name("ffn_gate")), matrix(name("ffn_down")))

  private val blocks = IArray.tabulate(model.layers)(Layer(_))
  // A still image fills both time slices that the patch embedding has a kernel for. Two
  // frames of a video go through one slice each.
  private val kernels = Dequant.all(file.tensor("v.patch_embd.weight")) +: model.secondKernel.map(Dequant.all).toSeq
  private def kernel(values: Array[Float]): Weight = weights.matrix("v.patch_embd", IArray(width, patchElems), values)
  private val embed    = kernel(kernels.reduce((a, b) => a.lazyZip(b).map(_ + _)))
  private val perFrame = Option.when(kernels.length == 2)(kernels.map(kernel))
  private val embedNorm        = gain("v.embedding_norm")
  private val (outGain, outShift) = (Dequant.all(file.tensor("mm.input_norm.weight")), Dequant.all(file.tensor("mm.input_norm.bias")))
  private val (first, firstBias)   = (matrix("mm.0"), weights.vector("mm.0.bias"))
  private val (second, secondBias) = (matrix("mm.2"), weights.vector("mm.2.bias"))
  private val middle               = file.tensor("mm.0.weight").rows

  // Queries and keys rotate in pairs. Each pair is made of a component and the component half
  // a head further on. The first half of the pairs rotates by the row of a patch, and the
  // second half by its column.
  private val quarter     = headDim / 4
  private val frequencies = Array.tabulate(headDim / 2)(pair => Math.pow(Lfm3Vision.RotaryBase, -(pair % quarter).toDouble / quarter))
  private val axes        = Array.tabulate(headDim / 2)(pair => if pair < quarter then 0 else 1)

  private val x      = backend.allocRows(maxCells, width)
  private val h      = backend.allocRows(maxCells, Math.max(width, patchElems))
  private val q      = backend.allocRows(maxCells, width)
  private val k      = backend.allocRows(maxCells, width)
  private val v      = backend.allocRows(maxCells, width)
  private val three  = backend.allocRows(maxCells, Math.multiplyExact(3, width))
  private val wide   = backend.allocRows(maxCells, hidden)
  private val gated  = backend.allocRows(maxCells, hidden)
  private val joined = backend.allocRows(model.maxTokens, Math.max(Math.multiplyExact(group, width), middle))
  private val result = backend.allocRows(model.maxTokens, Math.max(dim, middle))
  private val cache  = backend.kvCache(maxCells, Seq(kvHeads * headDim))

  def encode(prepared: PreparedImage): Array[Float] =
    val rows                = prepared.tokens
    val (columns, gridRows) = (prepared.columns * merge, prepared.rows * merge)
    require(rows <= model.maxTokens, s"image of $rows input rows exceeds the limit of ${model.maxTokens}")
    // The patches are in row order of the picture, because the convolutions need their
    // neighbours in place.
    val cells = for row <- 0 until gridRows; column <- 0 until columns yield Cell(column, row)
    val n     = cells.length

    def show(frame: Image, through: Weight, to: Buf): Unit =
      backend.write(h, frame.patchPixels(patch, cells, model.mean, model.std), n * patchElems)
      backend.matmul(h, n)(through -> to)
    (prepared.later, perFrame) match
      case (Some(later), Some(Seq(first, second))) =>
        show(prepared.image, first, x)
        show(later, second, q)
        backend.add(x, q, n * width)
      case (None, _) => show(prepared.image, embed, x)
      case _ => throw IllegalArgumentException("LFM3 needs v.patch_embd.weight.1 to encode a second frame")
    backend.rmsNorm(x, embedNorm, n, width, eps, x)

    val span   = Span(0, n, 0, causal = false) // every patch attends to every patch
    val places = AxisPositions(cells.toArray.flatMap(at => Array(at.row, at.column, 0)), axes)
    for b <- blocks do
      backend.rmsNorm(x, b.before, n, width, eps, h)
      b.mixer match
        case Mixer.Attention(wq, wk, wv, out, qNorm, kNorm) =>
          backend.matmul(h, n)(wq -> q, wk -> k, wv -> v)
          backend.attend(
            q, k, v, wide, 0, Seq(backend.Sequence(cache, span, Some(places))), heads, kvHeads, headDim,
            frequencies, RopePairing.SplitHalf, Some(qNorm), Some(kNorm), None, eps, (1.0 / Math.sqrt(headDim)).toFloat, Int.MaxValue,
          )
          backend.matmul(wide, n)(out -> h)
        case Mixer.Convolution(in, taps, out) =>
          backend.matmul(h, n)(in -> three)
          for (part, to) <- Seq(q, k, v).zipWithIndex do backend.columns(three, n, 3 * width, to * width, width, part)
          backend.gated(q, v, n * width, Activation.Linear) // the first multiplied by the third
          backend.gridConv(q, columns, gridRows, width, taps, wide)
          backend.gated(wide, k, n * width, Activation.Linear) // multiplied by the second
          backend.matmul(wide, n)(out -> h)
      backend.add(x, h, n * width)
      backend.rmsNorm(x, b.ffnBefore, n, width, eps, h)
      backend.matmul(h, n)(b.up -> wide, b.gate -> gated)
      backend.gated(gated, wide, n * hidden, Activation.Silu)
      backend.matmul(gated, n)(b.down -> h)
      backend.add(x, h, n * width)

    // Normalized, two by two patches side by side, and through the projector.
    val states = new Array[Float](Sizes.elements(n, width))
    backend.read(x, 0, states)
    loop(n)(cell => normalize(states, cell * width))
    val side = new Array[Float](Sizes.elements(rows, group, width))
    for ty <- 0 until prepared.rows; tx <- 0 until prepared.columns; dy <- 0 until merge; dx <- 0 until merge do
      val from = (ty * merge + dy) * columns + tx * merge + dx
      System.arraycopy(states, from * width, side, ((ty * prepared.columns + tx) * group + dy * merge + dx) * width, width)
    backend.write(joined, side, side.length)
    backend.matmul(joined, rows)(first -> result)
    backend.addBias(result, firstBias, rows, middle)
    backend.activate(result, rows * middle, Activation.GeluErf)
    backend.matmul(result, rows)(second -> joined)
    backend.addBias(joined, secondBias, rows, dim)
    backend.readArray(joined, 0, rows * dim)

  /** The state at `at` brought to zero mean and unit variance, with the projector's gain and shift. */
  private def normalize(states: Array[Float], at: Int): Unit =
    val mean     = sumOf(width)(i => states(at + i).toDouble) / width
    val variance = sumOf(width)(i => (states(at + i) - mean) * (states(at + i) - mean)) / width
    val scale    = 1.0 / Math.sqrt(variance + Lfm3VisionEncoder.ProjectorEps)
    loop(width)(i => states(at + i) = ((states(at + i) - mean) * scale * outGain(i) + outShift(i)).toFloat)

object Lfm3VisionEncoder:
  /** The epsilon of the norm in front of the projector, which is not the encoder's. */
  private val ProjectorEps = 1e-6
