package scallama.vision

import scallama.Sizes
import scallama.backend.{Activation, AxisPositions, Backend, RopePairing, Span, StoredProducts, WeightLoader}
import scallama.gguf.{Dequant, GgufFile, TensorInfo}
import scala.annotation.unroll

/** The layers of a vision transformer on a backend.
  *
  * It has pre-norm blocks. Each block has attention among all patches and a feed-forward part,
  * and there are biases everywhere. Encoders of model families fill in the patches, run the
  * layers, and turn the result into input rows of their language model.
  *
  * @param width      width of a patch's state
  * @param maxCells   the most patches in an image
  * @param named      what the file calls a tensor that encoder files call by the given name,
  *                   for encoders that are stored inside a model file under other names
  * @param perImage   whether the caller can supply a workspace for each image on a full card
  * @param activation the activation of the feed-forward part
  * @param asStored   whether matrices that the file stores quantized stay quantized
  *                   (`StoredProducts`) instead of being converted to half precision
  */
final class VisionTransformer[B <: Backend](
    val backend: B,
    file: GgufFile,
    val width: Int,
    val heads: Int,
    layers: Int,
    eps: Float,
    val maxCells: Int,
    named: String => String = identity,
    @unroll perImage: Boolean = false,
    @unroll activation: Activation = Activation.Gelu,
    @unroll asStored: Boolean = false,
):
  import backend.{Buf, Weight}

  /** The tensor an encoder file would call `name`. */
  def tensor(name: String): TensorInfo            = file.tensor(named(name))
  def tensorOpt(name: String): Option[TensorInfo] = file.tensorOpt(named(name))

  private val canStage = perImage && !backend.splitting
  val weights: WeightLoader[backend.type] = WeightLoader[backend.type](backend, file, canStage, if canStage then buffers else 0L)
  val headDim: Int                        = width / heads

  /** A product with a bias. */
  final class Linear(product: (Buf, Int, Buf) => Unit, bias: Weight, val out: Int):
    def apply(in: Buf, n: Int, to: Buf): Unit =
      product(in, n, to)
      backend.addBias(to, bias, n, out)

  private def multiplying(weight: () => Weight): (Buf, Int, Buf) => Unit = (in, n, to) => backend.matmul(in, n)(weight() -> to)
  private[vision] lazy val stored = StoredProducts[backend.type](backend, file)

  /** A product without a bias. */
  private[vision] def product(name: String): (Buf, Int, Buf) => Unit =
    val t = tensor(s"$name.weight")
    multiplying(weights.imageProduct(t, 0, t.rows))

  def linear(name: String): Linear =
    val t = tensor(s"$name.weight")
    Linear(if asStored then stored(t) else product(name), weights.vector(Dequant.all(tensor(s"$name.bias"))), t.rows)

  /** The product that a branch of a layer ends with. Where the file has a gain for each value
    * that the branch adds to the patches' states (`gain`), it is folded into the matrix and
    * its bias.
    */
  private def last(name: String, gain: String): Linear = tensorOpt(s"$gain.weight").map(Dequant.all).fold(linear(name)) { gains =>
    require(!asStored, s"$gain.weight scales a matrix that is kept as the file stores it")
    val t    = tensor(s"$name.weight")
    val bias = Dequant.all(tensor(s"$name.bias"))
    Linear(multiplying(weights.imageProduct(t, 0, t.rows, Some(gains))), weights.vector(Array.tabulate(bias.length)(i => bias(i) * gains(i))), t.rows)
  }

  /** A normalization to zero mean and unit variance, with a gain and a bias. */
  final class Norm(name: String):
    private val gain = weights.vector(Dequant.all(tensor(s"$name.weight")))
    private val bias = weights.vector(Dequant.all(tensor(s"$name.bias")))
    def apply(in: Buf, n: Int, dim: Int, to: Buf): Unit = backend.layerNorm(in, gain, bias, n, dim, eps, to)

  /** The patch embedding: a product over the pixels of a patch. Where a file has a second
    * kernel for a second video frame, a still image uses the sum of the two kernels.
    */
  private val kernels: Seq[Array[Float]] =
    val first = tensor("v.patch_embd.weight")
    require(first.shape.length == 2 || first.shape.length == 4,
      s"${first.name} has ${first.shape.length} dimensions (${first.shape.mkString("×")}); a patch embedding kernel is four: width, channels, rows, columns, or two when its patches are already flattened")
    // Both frames in one tensor, one frame after the other for every input and output channel.
    if VisionTransformer.packedFrames(first) then
      val (both, frame) = (Dequant.all(first), first.shape(2) * first.shape(3))
      Seq(0, 1).map(which => Array.tabulate(both.length / 2)(i => both((i / frame * 2 + which) * frame + i % frame)))
    else Dequant.all(first) +: tensorOpt("v.patch_embd.weight.1").map(Dequant.all).toSeq
  private def kernel(values: Array[Float]): Weight = weights.matrix("v.patch_embd", IArray(width, values.length / width), values)
  private val patchBias                           = weights.vector(tensorOpt("v.patch_embd.bias").fold(new Array[Float](width))(Dequant.all))
  private val patchEmbed: Linear =
    val image = kernel(kernels.reduce((a, b) => a.lazyZip(b).map(_ + _)))
    Linear(multiplying(() => image), patchBias, width)
  // A kernel for each of two frames of a video, where the file has two.
  private val perFrame: Option[Seq[Weight]] = Option.when(kernels.length == 2)(kernels.map(kernel))
  val patchElems: Int = Math.toIntExact(patchPixels)
  private def patchPixels: Long =
    val first = tensor("v.patch_embd.weight")
    if VisionTransformer.packedFrames(first) then first.elems / 2 / width else first.elems / width

  /** Bytes of the `Patches` for the largest image. A merger's rows are no wider than a layer's (`Patches`). */
  private def buffers: Long =
    val inner = Seq("ffn_up", "ffn_down").map(part => tensor(s"v.blk.0.$part.weight").rows).max
    4L * maxCells * (3L * width + patchPixels.max(width) + inner.max(width)) + backend.kvCacheBytes(maxCells, Seq(width))

  private final class Layer(i: Int):
    private def name(part: String) = s"v.blk.$i.$part"
    // Queries, keys and values are separate products, or the three thirds of one.
    val Seq(q, k, v) = tensorOpt(name("attn_qkv.weight")) match
      case Some(joint) =>
        val bias = Dequant.all(tensor(name("attn_qkv.bias")))
        (0 until 3).map(third => Linear(multiplying(weights.imageProduct(joint, third * width, width)), weights.vector(bias.slice(third * width, (third + 1) * width)), width))
      case None => Seq("attn_q", "attn_k", "attn_v").map(part => linear(name(part)))
    val out: Linear = last(name("attn_out"), name("ls1"))
    val norm1: Norm = Norm(name("ln1"))
    val norm2: Norm = Norm(name("ln2"))
    // Some files name the two feed-forward products the other way round; the first one widens.
    val Seq(down, up) = Seq(linear(name("ffn_up")), last(name("ffn_down"), name("ls2"))).sortBy(_.out)

  require(layers > 0, s"vision.block_count is $layers, where at least one layer is needed")
  private val blocks = IArray.tabulate(layers)(Layer(_))
  private val hidden = blocks.iterator.map(_.up.out).max

  /** State for up to `cells` patches. The caller can keep it for every image, or give it
    * back as soon as one frame has been read.
    */
  private[vision] final class Patches(cells: Int, take: Int => Buf, cache: backend.KvCache, middle: Int = 0, result: Int = 0):
    require(cells > 0 && cells <= maxCells, s"vision encoder accepts 1 to $maxCells patches, got $cells")

    private def check(n: Int): Unit =
      require(n > 0 && n <= cells, s"pass of $n patches outside workspace capacity 1 to $cells")

    private def buffer(columns: Int): Buf = take(Math.multiplyExact(cells, columns))

    /** The patches' states. */
    val x: Buf = buffer(width)
    private val h     = buffer(Math.max(width, patchElems))
    private val q     = buffer(width)
    private val v     = buffer(width.max(result))
    // Keys are in the cache by the time the feed-forward product needs its output.
    private val wide  = buffer(hidden.max(middle).max(width))

    // After a layer only the residual x survives. A merger can normalize, widen, and project
    // in these three idle buffers until the next layer. The merger's widths are given per
    // patch and rounded up for a whole group.
    private[vision] def joined: Buf = q
    private[vision] def intermediate: Buf = wide
    private[vision] def projected: Buf = v

    /** Embeds `n` patches given as pixels (`patchElems` values each) into `x`. */
    def embed(pixels: Array[Float], n: Int): Unit =
      check(n)
      backend.write(h, pixels, n * patchElems)
      patchEmbed(h, n, x)

    /** Embeds `n` patches of two frames of a video into `x`. Each frame uses the kernel for
      * its place in time.
      */
    def embed(pixels: Array[Float], later: Array[Float], n: Int): Unit = perFrame match
      case Some(Seq(first, second)) =>
        check(n)
        backend.write(h, pixels, n * patchElems)
        backend.matmul(h, n)(first -> x)
        backend.write(h, later, n * patchElems)
        backend.matmul(h, n)(second -> q)
        backend.add(x, q, n * width)
        backend.addBias(x, patchBias, n, width)
      case _ => throw IllegalArgumentException(s"${named("v.patch_embd.weight")} needs kernels for both frames to encode a pair")

    /** Adds `values` (`n × width`) to `x`. */
    def add(values: Array[Float], n: Int): Unit =
      check(n)
      backend.write(h, values, n * width)
      backend.add(x, h, n * width)

    /** Runs the layers over the `n` patches in `x`.
      *
      * @param places  the rotary positions of the patches, for encoders that use them, with
      *                the frequency of each pair
      * @param windows the groups of rows that see only each other in a layer, by the layer's
      *                number; None where every patch attends to every patch
      * @param pairing which components of a query or key rotate together
      * @param after   called with the number of each layer once `x` holds its output
      */
    def run(n: Int, places: Option[(AxisPositions, Array[Double])] = None, windows: Int => Option[Seq[Span]] = _ => None,
        pairing: RopePairing = RopePairing.SplitHalf)(after: Int => Unit = _ => ()): Unit =
      check(n)
      val span  = Span(0, n, 0, causal = false) // every patch attends to every patch
      val scale = (1.0 / Math.sqrt(headDim)).toFloat
      for (layer, i) <- blocks.zipWithIndex do
        layer.norm1(x, n, width, h)
        layer.q(h, n, q)
        layer.k(h, n, wide)
        layer.v(h, n, v)
        for (at, frequencies) <- places; turned <- Seq(q, wide) do
          backend.rope(turned, span, heads, headDim, frequencies, pairing, Some(at))
        windows(i) match
          case Some(groups) =>
            backend.encoderAttention(q, wide, v, groups, heads, headDim, scale, h)
            layer.out(h, n, v)
            backend.add(x, v, n * width)
          case None =>
            backend.kvStore(cache, 0, span, wide, v)
            backend.attention(q, cache, 0, span, heads, heads, headDim, scale, Int.MaxValue, v)
            layer.out(v, n, h)
            backend.add(x, h, n * width)
        layer.norm2(x, n, width, h)
        layer.up(h, n, wide)
        backend.activate(wide, n * layer.up.out, activation)
        layer.down(wide, n, h)
        backend.add(x, h, n * width)
        after(i)

    /** Gather a square of patches into the channels of one row, in raster order. */
    def mergePatches(columns: Int, lines: Int, merge: Int, joined: Buf): Unit =
      val n = Math.multiplyExact(columns, lines)
      check(n)
      val group = Sizes.elements(merge, merge)
      val states = new Array[Float](Sizes.elements(n, width))
      backend.read(x, 0, states)
      val rows = n / group
      val beside = new Array[Float](Sizes.elements(rows, group, width))
      for ty <- 0 until lines / merge; tx <- 0 until columns / merge; dy <- 0 until merge; dx <- 0 until merge do
        System.arraycopy(states, ((ty * merge + dy) * columns + tx * merge + dx) * width, beside, ((ty * (columns / merge) + tx) * group + dy * merge + dx) * width, width)
      backend.write(joined, beside, beside.length)

  private[vision] val temporary = canStage && weights.stagesImages

  // Encoders that manage their own workspace supply it to the layer run. Otherwise the
  // workspace is allocated at load, before a split reports readiness.
  private lazy val standard = Patches(maxCells, backend.alloc, backend.kvCache(maxCells, Seq(width)))
  if !perImage then standard: Unit
  export standard.{x, embed, add, run, mergePatches}

object VisionTransformer:
  /** The two temporal kernels can share a tensor with a separate dimension for time. */
  private[vision] def packedFrames(kernel: TensorInfo): Boolean = kernel.shape.length == 4 && kernel.shape(1) == 2
