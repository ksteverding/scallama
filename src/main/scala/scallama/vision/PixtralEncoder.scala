package scallama.vision

import scallama.Sizes
import scallama.loop
import scallama.backend.{Activation, AxisPositions, Backend, EncoderSpans, Span}
import scallama.gguf.Dequant

/** The Pixtral vision tower, its patch merger, and its projection into the input rows of the
  * language model. Every patch of a picture sees every other patch. Only the language model
  * sees the row breaks.
  */
final class PixtralEncoder(val model: PixtralVision, val backend: Backend) extends ImageEncoder:
  import backend.{Buf, Weight}
  import model.{dim, eps, file, headDim, heads, hidden, merge, width}

  private val sizes = PixtralEncoder.Sizes(model)
  import sizes.{group, patchElems}

  // The backend receives the stored matrices as they are. Matrix products on the device and
  // on the mapped processor can both read Q8_0 directly. The embedding kernel only needs its
  // last three axes flattened.
  private def weight(name: String): Weight = backend.weight(file.tensor(s"$name.weight"))
  private val embed = backend.weight(file.tensor("v.patch_embd.weight").copy(shape = IArray(width, patchElems)))
  private val pre   = weight("v.pre_ln")

  private final class Block(i: Int):
    private def part(name: String) = weight(s"v.blk.$i.$name")
    val (ln1, ln2)       = (part("ln1"), part("ln2"))
    val (q, k, v, out)   = (part("attn_q"), part("attn_k"), part("attn_v"), part("attn_out"))
    val (up, gate, down) = (part("ffn_up"), part("ffn_gate"), part("ffn_down"))

  private val blocks    = IArray.tabulate(model.layers)(Block(_))
  private val norm      = weight("mm.input_norm")
  private val merger    = weight("mm.patch_merger")
  private val first     = weight("mm.1")
  private val second    = weight("mm.2")
  private val separator = Dequant.all(file.tensor("v.token_embd.img_break"))

  // The row uses the even frequencies, and the column uses the odd ones. Each axis has its
  // own half of the pairs. `pairing` says where the two parts of a pair are.
  private val quarter = headDim / 4
  private val axes    = Array.tabulate(headDim / 2)(_ / quarter)
  private val frequencies = Array.tabulate(headDim / 2) { i =>
    val exponent = 4 * (i % quarter) + 2 * axes(i)
    Math.pow(model.base, -exponent.toDouble / headDim)
  }
  // Resolve the attention kernels before the decoder sizes its expert cache.
  private val attend = backend.encoderOps.bindAttention(heads, headDim, (1.0 / Math.sqrt(headDim)).toFloat)

  private val x = backend.alloc(sizes.states)
  private val h = backend.alloc(sizes.input)
  private val q = backend.alloc(sizes.wide)
  private val k = backend.alloc(sizes.wide)
  private val v = backend.alloc(sizes.states)

  def encode(image: PreparedImage): Array[Float] = run(image, None)

  /** Exposes intermediate rows for comparison with the independent reference. */
  private[scallama] def trace(image: PreparedImage)(observe: (String, Array[Float]) => Unit): Array[Float] =
    run(image, Some(observe))

  private def read(from: Buf, count: Int): Array[Float] =
    backend.readArray(from, 0, count)

  private def run(image: PreparedImage, observe: Option[(String, Array[Float]) => Unit]): Array[Float] =
    val cells = Sizes.elements(image.columns, image.rows)
    require(cells <= model.maxTokens, s"image of $cells cells exceeds the limit of ${model.maxTokens}")
    require(image.tokens == cells + image.rows - 1, "Pixtral needs one break between rows of the image")
    val n       = Sizes.elements(cells, group)
    val columns = image.columns * merge
    val span    = Span(0, n, 0, causal = false)
    // One span needs no index table. Its table argument can borrow the idle input buffer.
    val spans   = EncoderSpans(Vector(span), h)
    val at      = new Array[Int](Sizes.elements(n, 3))
    loop(n) { i =>
      at(i * 3) = i / columns
      at(i * 3 + 1) = i % columns
    }
    val places = Some(AxisPositions(at, axes))
    val pixels = model.pixels(image)
    observe.foreach(_("pixels", pixels))
    backend.write(h, pixels, n * patchElems)
    backend.matmul(h, n)(embed -> x)
    observe.foreach(_("patches", read(x, n * width)))
    backend.rmsNorm(x, pre, n, width, eps, x)
    observe.foreach(_("normalized", read(x, n * width)))

    for (b, i) <- blocks.zipWithIndex do
      backend.rmsNorm(x, b.ln1, n, width, eps, h)
      backend.matmul(h, n)(b.q -> q, b.k -> k, b.v -> v)
      backend.rope(q, span, heads, headDim, frequencies, model.pairing, places)
      backend.rope(k, span, heads, headDim, frequencies, model.pairing, places)
      if i == 0 then observe.foreach { show =>
        show("q", read(q, n * width))
        show("k", read(k, n * width))
      }
      attend(q, k, v, spans, h)
      backend.matmul(h, n)(b.out -> v)
      backend.add(x, v, n * width)
      feedForward(b, n)
      observe.foreach(_(s"block$i", read(x, n * width)))

    backend.rmsNorm(x, norm, n, width, eps, x)
    unfold(image.columns, image.rows)
    backend.matmul(h, cells)(merger -> x)
    observe.foreach(_("merged", read(x, cells * width)))
    backend.matmul(x, cells)(first -> q)
    backend.activate(q, cells * dim, Activation.Gelu)
    backend.matmul(q, cells)(second -> k)
    val projected = read(k, cells * dim)
    observe.foreach(_("projected", projected))
    val rows = withBreaks(image, projected)
    observe.foreach(_("rows", rows))
    rows

  /** Attention has read Q and K by this point, so their buffers have room for one strip of the
    * two wider products. Each strip writes its result over its part of the normalized input
    * in h. Every strip after the first uses v as scratch space.
    */
  private def feedForward(b: Block, n: Int): Unit =
    backend.rmsNorm(x, b.ln2, n, width, eps, h)
    val strips = Math.ceilDiv(n, sizes.wide / hidden)
    val batch  = Math.ceilDiv(n, strips)
    for from <- 0 until n by batch do
      val rows = batch.min(n - from)
      val part = if from == 0 then h else v
      if from > 0 then backend.copy(h, from * width, part, 0, rows * width)
      backend.matmul(part, rows)(b.up -> q, b.gate -> k)
      backend.gatedMatmul(k, q, rows, hidden, Activation.Silu)(b.down -> part)
      if from > 0 then backend.copy(part, 0, h, from * width, rows * width)
    backend.add(x, h, n * width)

  /** Groups the patches of each square by channel, then by row and column within the square.
    * The patches in each row of squares can change order independently of the other rows.
    */
  private def unfold(columns: Int, rows: Int): Unit =
    val stride = Sizes.elements(columns, group, width)
    val states = read(x, rows * stride)
    val strip  = new Array[Float](stride)
    loop(rows) { row =>
      loop(columns) { col =>
        loop(group) { p =>
          val patch = (p / merge * columns + col) * merge + p % merge
          val start = row * stride + patch * width
          loop(width)(c => strip((col * width + c) * group + p) = states(start + c))
        }
      }
      System.arraycopy(strip, 0, states, row * stride, stride)
    }
    backend.write(h, states, states.length)

  private def withBreaks(image: PreparedImage, projected: Array[Float]): Array[Float] =
    if image.rows == 1 then projected
    else
      val stride = image.columns * dim
      val out    = new Array[Float](Math.multiplyExact(image.tokens, dim))
      loop(image.rows) { row =>
        val start = row * (stride + dim)
        System.arraycopy(projected, row * stride, out, start, stride)
        if row + 1 < image.rows then System.arraycopy(separator, 0, out, start + stride, dim)
      }
      out

object PixtralEncoder:
  private final class Sizes(model: PixtralVision):
    import model.{dim, hidden, maxTokens, merge, patch, width}
    val group      = Math.multiplyExact(merge, merge)
    val patchElems = scallama.Sizes.rgbSize(patch, patch)
    private val n  = Math.multiplyExact(maxTokens, group)
    val states     = Math.multiplyExact(n, width)
    val input      = states.max(Math.multiplyExact(n, patchElems))
    val wide       = states.max(hidden).max(Math.multiplyExact(maxTokens, dim))

  /** The five activation buffers kept alongside the encoder's weights. */
  private[scallama] def workspaceBytes(model: PixtralVision): Long =
    val sizes = Sizes(model)
    4L * (2L * sizes.states + sizes.input + 2L * sizes.wide)
