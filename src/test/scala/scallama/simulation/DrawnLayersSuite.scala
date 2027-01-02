package scallama.simulation

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, SoftCard}
import scallama.properties.Draw
import scallama.Fixtures.{f32Tensor, randomVector, relativeError}
import scallama.backend.*
import scallama.cuda.CudaBackend
import scallama.gguf.GgmlType
import scallama.model.DeviceNeeds

/** One layer at a time with shapes drawn at random, on the card and on the processor: heads of every
  * width, layers beside others of any width, windows, several conversations in a pass, and experts of
  * every weight type in every form. A model file has a few shapes only, and the way through the
  * kernels goes by the shape. A failure names its case, which `SCALLAMA_SIMULATE=FROM-TO` runs again.
  */
class DrawnLayersSuite extends CardSuite, DrawnCases:
  // The first case with a shape compiles its kernels.
  override val cardLimit = 10.minutes

  private final case class Runs(rows: Seq[Int], causal: Boolean)

  /** `steps`: how many rows each conversation adds in each pass. */
  private final case class Attention(headDim: Int, kvHeads: Int, group: Int, beside: Seq[Int], window: Int, compact: Boolean, paged: Boolean,
      normed: Boolean, pairing: RopePairing, steps: Seq[Runs], seed: Long):
    val heads: Int = kvHeads * group
    val width: Int = kvHeads * headDim
    // The drawn layer is there twice, so that a value written past the first is read in the second.
    val widths: Seq[Int] = beside ++ Seq(width, width) ++ beside
    val layers: Range = beside.size until beside.size + 2
    val positions: Int = steps.map(_.rows.max).sum
    val most: Int = steps.map(_.rows.max).max

    /** What the two layers put out in every pass. */
    def outputs(b: Backend): Seq[Array[Float]] =
      val layout =
        if compact then KvLayout.windowed(positions, widths.toIndexedSeq, widths.map(_ => window).toIndexedSeq)(_ => most) else KvLayout.dense(positions, widths)
      val caches = steps.head.rows.map(_ => if paged && b.supportsPagedKv then b.pagedKvCache(layout) else b.kvCache(layout))
      val frequencies = Array.tabulate(headDim / 2)(i => math.pow(10000, -2.0 * i / headDim))
      def gain(id: Int) = Option.when(normed)(b.weight(f32Tensor(s"gain$id", 1, headDim, randomVector(headDim, seed + id, 0.1f).map(_ + 1f))))
      val (queryGain, keyGain) = (gain(1), gain(2))
      val passes = for (Runs(added, causal), step) <- steps.zipWithIndex yield
        val before = caches.indices.map(s => steps.take(step).map(_.rows(s)).sum)
        val starts = added.scanLeft(0)(_ + _)
        val sequences = for (cache, s) <- caches.zipWithIndex if added(s) > 0 yield
          b.prepareKvAppend(cache, before(s), before(s) + added(s))
          b.Sequence(cache, Span(starts(s), added(s), before(s), causal), None)
        val rows = starts.last
        layers.flatMap { layer =>
          def buffer(wide: Int, id: Int) =
            val values = randomVector(rows * wide, seed + 100 * step + 10 * layer + id)
            val buf = b.alloc(values.length); b.write(buf, values, values.length); buf
          val (q, k, v, out) = (buffer(heads * headDim, 1), buffer(width, 2), buffer(width, 3), b.alloc(rows * heads * headDim))
          b.attend(q, k, v, out, layer, sequences, heads, kvHeads, headDim, frequencies, pairing, queryGain, keyGain, None, 1e-6f,
            (1 / math.sqrt(headDim)).toFloat, window)
          val got = new Array[Float](rows * heads * headDim); b.read(out, 0, got); got
        }.toArray
      val blocks = Option.unless(compact)(caches.indices.flatMap(s => layers.flatMap(blockOf(b, caches(s), s, _))).toArray)
      caches.foreach(b.releaseKv)
      passes ++ blocks

    /** What the last rows of conversation `s` read as one block that sees the rows before it from the middle on, as
      * the layers of a block drafter with a window do. Every row of the block reads the same keys.
      */
    private def blockOf(b: Backend, cache: b.KvCache, s: Int, layer: Int): Array[Float] =
      val written = steps.map(_.rows(s)).sum
      val rows = written.min(4)
      val (q, out) = (b.alloc(rows * heads * headDim), b.alloc(rows * heads * headDim))
      b.write(q, randomVector(rows * heads * headDim, seed + 1000 + 10 * layer + s), rows * heads * headDim)
      val at = written - rows
      b.attention(q, cache, layer, Span(0, rows, at, causal = false, keyStart = at / 2), heads, kvHeads, headDim, (1 / math.sqrt(headDim)).toFloat, Int.MaxValue, out)
      val got = new Array[Float](rows * heads * headDim); b.read(out, 0, got); got

    def apart(card: Backend, processor: Backend, most: Double): Option[String] =
      val wrong = for
        ((got, expected), step) <- outputs(card).zip(outputs(processor)).zipWithIndex
        ((a, e), row) <- got.grouped(heads * headDim).zip(expected.grouped(heads * headDim)).zipWithIndex
        error = relativeError(a, e) if !(error <= most)
      yield s"pass $step row $row is $error off${if a.exists(_.isNaN) then ", the card's is no number" else ""}${if e.exists(_.isNaN) then ", the processor's is no number" else ""}, heads ${a.grouped(headDim).zip(e.grouped(headDim)).zipWithIndex.collect { case ((x, y), h) if !(relativeError(x, y) <= most) => h }.mkString(" ")}"
      Option.when(wrong.nonEmpty)(s"${wrong.size} rows wrong, first ${wrong.head}")

  /** Heads as wide as models have them, and some that none has yet. */
  private val HeadDims = Seq(32, 40, 48, 64, 72, 80, 96, 112, 128, 160, 192, 256, 320, 384, 512, 640, 768)
  private val Widest   = 2048
  private def attention(number: Int, draw: Draw): Attention =
    val headDim = HeadDims(number % HeadDims.size)
    val kvHeads = draw.pick((1 to 12).filter(_ * headDim <= Widest))
    val group   = draw.pick((1 to 6).filter(_ * kvHeads * headDim <= 2 * Widest))
    val conversations = draw.between(1, 3)
    val long  = draw.chance(40)
    val steps = Seq.tabulate(4) { step =>
      val most = if step == 0 then (if long then 150 else 40) else if draw.chance(30) then 24 else 3
      Runs(Seq.fill(conversations)(draw.between(1, most)), causal = !draw.chance(10))
    }
    val window = if draw.chance(50) then Int.MaxValue else draw.pick(Seq(1, 7, 32, 65, 100))
    // A row that looks ahead is read whole, so its rows never leave the window.
    val compact = window < Int.MaxValue && steps.forall(_.causal) && draw.chance(50)
    // A narrow layer before it puts a layer's rows at an address that is no multiple of anything.
    val beside = Seq.fill(draw.pick(Seq(0, 1, 1, 2)))(draw.pick(Seq(0, 1, 33, 67, 96)))
    Attention(headDim, kvHeads, group, beside, window, compact, paged = !compact && draw.chance(40), normed = draw.chance(50),
      draw.pick(Seq(RopePairing.SplitHalf, RopePairing.Adjacent)), steps, number * 1000L)

  for
    (name, exact, format, way) <- Seq(
      ("as the engine chooses", false, KvCacheType.Native, None), ("exact", true, KvCacheType.Native, None),
      ("packed", false, KvCacheType.Q8, None), ("packed, row by row", false, KvCacheType.Q8, Some("rows")),
      ("row by row", false, KvCacheType.Native, Some("rows")), ("by the kernel for batches", false, KvCacheType.Native, Some("kernel")))
    // Each kind of card for what the engine takes by itself, and one of them for the ways that are asked for.
    kind <- if exact || way.isDefined then SoftCard.kinds.take(1) else SoftCard.kinds
  do
    test(s"attention of any shape $name is the processor's${kind.fold("")(k => s", card $k")}") {
      onCard(kind) {
        Using.resources(CudaBackend(exact = exact, kvCacheType = format, attentionBy = way), CpuBackend(kvCacheType = format)) { (card, processor) =>
          check(2 * HeadDims.size)(attention)(_.apart(card, processor, if exact then 1e-4 else 5e-3))
        }
      }
    }

  /** In which tensors a file has its experts. */
  private enum Form:
    case Separate, Fused, Ungated

  private final case class Experts(form: Form, count: Int, used: Int, in: GgmlType, out: GgmlType, rows: Int, slots: Option[Int], routing: ExpertRouting, seed: Long):
    private val (dim, hidden) = (256, 256)
    private def matrix(name: String, tpe: GgmlType, rows: Int, cols: Int) = ExpertFixture.quantized(name, IArray(count, rows, cols), tpe, seed + name.length)
    private val gates  = if form == Form.Separate then Seq("gate", "up").map(matrix(_, in, hidden, dim)) else Seq(matrix("up", in, if form == Form.Fused then 2 * hidden else hidden, dim))
    private val down   = matrix("down", out, dim, hidden)
    private val router = f32Tensor("router", count, dim, randomVector(count * dim, seed, 0.05f))
    private val choice = f32Tensor("choice", 1, count, randomVector(count, seed + 1, 0.01f))
    /** How far the card may be off: a down matrix written anew has 8 bits a value, which only blocks of whole numbers up to that keep. */
    def most(exact: Boolean): Double =
      if !exact then 5e-2 else if DeviceNeeds.rewrittenDown(out, scaled = false) && !Set(GgmlType.Q5_0, GgmlType.Q1_0)(out) then 2e-2 else 1e-4
    /** Room for so many experts: a slot holds an expert as it is stored, or its down matrix written anew. */
    def pool: Option[Long] = slots.map(_ * (gates ++ Seq(down)).map(t => t.data.byteSize().max(DeviceNeeds.onDevice(t))).sum / count)

    def outputs(b: Backend): Array[Float] =
      val out = b.alloc(rows * dim)
      val x   = b.alloc(rows * dim)
      b.write(x, randomVector(rows * dim, seed + 2), rows * dim)
      form match
        case Form.Ungated =>
          val run = b.squaredExperts(gates.head, down, choice, used, routing)
          b.prefetch(0L)
          run(x, b.weight(router), rows, out)
        case _ =>
          val set = if form == Form.Fused then b.fusedExperts(gates.head, down, used, None) else b.experts(gates.head, gates.last, down, used)
          b.prefetch(0L)
          b.expertFfn(x, rows, b.weight(router), set, used, Activation.Silu, routing, out)
      val got = new Array[Float](rows * dim); b.read(out, 0, got); got

  private val Stored = GgmlType.values.toSeq.filter(_ != GgmlType.F8_E4M3)
  private def experts(number: Int, draw: Draw): Experts =
    val count = draw.between(4, 16)
    val used  = draw.between(1, 4)
    val form  = draw.pick(Form.values.toSeq)
    // A factor on the shares comes with the sigmoid alone.
    val routing = if form != Form.Ungated && draw.chance(50) then ExpertRouting() else ExpertRouting(ExpertGating.Sigmoid, scale = draw.between(1, 2).toFloat)
    // Every type has its turn as a down matrix. The card writes one anew where it has no kernel for its type; the others it takes as they are stored.
    // Gate and up in one tensor of MXFP4 are refused by name (docs/limitations.md).
    val in = draw.pick(Stored.filter(tpe => DeviceNeeds.nativeFormats(tpe) && !(form == Form.Fused && tpe == GgmlType.MXFP4)))
    Experts(form, count, used, in, Stored(number % Stored.size), draw.pick(Seq(1, 2, 5, 9, 17, 40, 90)),
      Option.when(used < count && draw.chance(40))(draw.between(used + 1, count)), routing, number * 1000L)

  for exact <- Seq(false, true); kind <- if exact then SoftCard.kinds.take(1) else SoftCard.kinds do
    test(s"experts of any type in any form are the processor's${if exact then ", exact" else ""}${kind.fold("")(k => s", card $k")}") {
      onCard(kind) {
        check(2 * Stored.size)(experts) { drawn =>
          val expected = Using.resource(CpuBackend())(drawn.outputs(_))
          val got      = Using.resource(CudaBackend(exact = exact, expertCacheBytes = drawn.pool))(drawn.outputs(_))
          val error    = relativeError(got, expected)
          Option.when(!(error <= drawn.most(exact)))(s"$error off")
        }
      }
    }
