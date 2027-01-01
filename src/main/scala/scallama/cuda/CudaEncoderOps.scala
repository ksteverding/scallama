package scallama.cuda

import scallama.Sizes
import scallama.backend.{Activation, EncoderLayout, EncoderOps, EncoderRegion, EncoderSpans, MeasureMode, Rotation, Span, TrialConditions}
import scallama.cuda.CudaBackend.{code, DevBuf, DevWeight}
import scallama.gguf.GgmlType
import scallama.model.Pooling
import java.util.Arrays

private[cuda] final class CudaEncoderOps(driver: Driver, arena: DeviceMemory, kernels: Kernels, products: Products, batched: Boolean, workspace: EncoderWorkspace,
    stable: Boolean = false, read: () => TrialConditions = () => TrialConditions.host)
    extends EncoderOps[DevBuf, DevWeight]:
  private val module = kernels.load("encoder.cu")
  private lazy val attend = module.kernel("encoder_attention")
  private lazy val split = module.kernel("encoder_split_rotary")
  private lazy val normalize = module.kernel("encoder_post_norm")
  private lazy val activate = module.kernel("encoder_activate")
  private lazy val activateHalf = module.kernel("encoder_activate_half")
  private lazy val reduce = module.kernel("encoder_pool")
  private lazy val sumPool = module.kernel("encoder_pool_sum")
  private lazy val finishPool = module.kernel("encoder_pool_finish")
  private val fast = batched && driver.target.atLeast((6, 1))
  private val asked = EncoderAttention.overrideWay
  private lazy val tiled = Option.when(kernels.attendBatch.nonEmpty) {
    val tiles = kernels.load("attention.cu", Map("ENCODER_BATCH" -> "1"))
    CudaEncoderOps.TiledWidths.map(d => d -> tiles.kernel(s"encoder_attention_d$d")).toMap
  }.getOrElse(Map.empty)
  def budget: Option[Long] = Some(workspace.budget)
  override def synchronize(): Unit = driver.synchronize()

  def scratch[A](layout: EncoderLayout)(run: (EncoderRegion => DevBuf) => A): A =
    EncoderCounters.pass(layout.rows)(driver.profileEncoder(layout.rows)(workspace.use(layout)(base => run(r => DevBuf(base.floats(r.offset), Some(r.size.toLong))))))

  override def fullScratch[A](layout: EncoderLayout)(run: (EncoderRegion => DevBuf) => A): A =
    scratch(layout)(view => complete(layout.rows, layout.sentences)(run(view)))

  override def calibrate(groups: Seq[Seq[DevWeight]], rows: Int, measuring: MeasureMode): Unit =
    if fast then
      Trials.watching("encoder products", read) {
        workspace.betweenReclaims(workspace.exclusively(arena.trialScratch(products.calibrate(groups.map(_.map(_ -> rows)), measuring))))
      }

  def prepare(spans: EncoderSpans[DevBuf]): Unit =
    if spans.texts.size > 1 then
      val table = new Array[Int](spans.rows + Sizes.elements(2, spans.texts.size) + 1)
      spans.texts.zipWithIndex.foreach { (span, i) =>
        Arrays.fill(table, span.row0, span.row0 + span.n, i)
        table(spans.rows + i) = span.row0
      }
      table(spans.rows + spans.texts.size) = spans.rows
      spans.order.copyToArray(table, spans.rows + spans.texts.size + 1)
      driver.upload(spans.table.ptr, table)

  private def table(spans: EncoderSpans[DevBuf]): DevPtr = if spans.texts.size == 1 then DevPtr.Null else spans.table.ptr
  private def biasPtr(bias: Option[DevWeight]): DevPtr = bias.fold(DevPtr.Null) { b =>
    require(b.tpe == GgmlType.F32, "encoder biases must be F32")
    b.ptr
  }

  def matmul(x: DevBuf, rows: Int)(pairs: (DevWeight, DevBuf)*): Unit =
    if fast then products.matmul(x.ptr, rows, pairs.map((w, y) => w -> y.ptr))
    else pairs.foreach { (w, y) => kernels.floatMatmul(w.tpe, w.ptr, x.ptr, y.ptr, w.rows, w.cols, rows, independent = true) }

  def splitRotary(packed: DevBuf, q: DevBuf, k: DevBuf, v: DevBuf, spans: EncoderSpans[DevBuf], heads: Int, width: Int, rotation: Rotation): Unit =
    val pairs = Math.ceilDiv(width, 2)
    val frequencies = if width < 2 then DevPtr.Null else arena.table(rotation.frequencies)
    split.launch(Kernels.blocks(spans.rows.toLong * heads * pairs, 256), 1, 256)(packed.ptr, q.ptr, k.ptr, v.ptr, table(spans),
      frequencies, spans.rows, heads, width, rotation.pairing.splitPairs(width).getOrElse(-1))

  // Stable batching keeps the first route for every length. Until trials while
  // serving settle, they would give the same text vectors that differ in their last digits.
  private val atWork = !stable && Overrides.named("encoder_plan", None, CudaEncoderOps.PlanWays)(identity).forall(_ == "passes")
  private val trials = scala.collection.mutable.Map.empty[Int, EncoderPassTrials]
  private val geometry = scala.collection.mutable.Map.empty[(Int, Int, Float), Launches]
  private val Short = Kernels.MaxTileRows

  private def complete[A](rows: Int, sentences: Int)(pass: => A): A =
    if !atWork || sentences != 1 || rows > Short then pass
    else products.shortPass(rows) {
      trials.getOrElseUpdate(rows, EncoderPassTrials(products.encoderChoices(rows) ++
        geometry.valuesIterator.flatMap(_.choices(rows)), read = read)).run(pass)
    }

  override def bindAttention(heads: Int, width: Int, scale: Float): Attend =
    geometry.getOrElseUpdate((heads, width, scale), new Launches(heads, width, scale)).apply

  private final class Launches(heads: Int, width: Int, scale: Float):
    private val grouped = EncoderAttention.grouped(asked, CudaEncoderOps.TiledWidths(width) && kernels.attendBatch.nonEmpty)
    private val kernel = Option.when(grouped)(tiled(width))
    private val most = kernel.fold(1)(_.maxBlockThreads / Kernels.Warp)
    asked.flatMap(_.warps).foreach(n => require(n <= most, s"SCALLAMA_ENCODER_ATTENTION=grouped-$n exceeds the kernel limit of $most warps"))
    private def block(route: Option[EncoderAttention.Route], tiles: Int, count: Int) =
      EncoderAttention.block(route, most, tiles, heads * count, driver.multiprocessors)
    // Resolve the launch geometry for a single text once at load.
    private val short = Array.tabulate(Short + 1)(n => block(asked, Math.ceilDiv(n.max(1), EncoderSpans.Tile), 1))
    private val portable = Array.fill(Short + 1)(!grouped)
    def choices(n: Int): Option[EncoderPassTrials.Choice] = Option.when(grouped && asked.isEmpty) {
      val tiles = Math.ceilDiv(n, EncoderSpans.Tile)
      val routes = EncoderAttention.Route.values.filter(r => r == EncoderAttention.Route.Portable || r.warps.exists(w => w <= most && w <= tiles))
      EncoderPassTrials.Choice(s"attention $heads x $width at $n rows", "load" +: routes.toVector.map(_.name), name => {
        val route = routes.find(_.name == name)
        portable(n) = route.contains(EncoderAttention.Route.Portable)
        short(n) = block(route, tiles, 1)
      })
    }

    def apply(q: DevBuf, k: DevBuf, v: DevBuf, spans: EncoderSpans[DevBuf], out: DevBuf): Unit =
      val singleton = spans.texts.size == 1 && spans.rows <= Short
      if !grouped || (singleton && portable(spans.rows)) then
        attend.launch(Math.ceilDiv(spans.rows, 4), heads, 4 * Kernels.Warp)(
          q.ptr, k.ptr, v.ptr, table(spans), out.ptr, spans.rows, heads, width, scale)
      else
        val bounds = if spans.texts.size == 1 then DevPtr.Null else spans.table.ptr.floats(spans.rows)
        for group <- spans.groups do
          val plan = if singleton then short(spans.rows) else block(asked, group.tiles, group.count)
          val blocks = Math.ceilDiv(group.tiles, plan.tiles)
          val order = if bounds == DevPtr.Null then DevPtr.Null else bounds.floats(spans.texts.size + 1 + group.first)
          kernel.get.launch(blocks * group.count, heads, plan.warps * Kernels.Warp)(
            q.ptr, k.ptr, v.ptr, out.ptr, bounds, order, spans.rows, heads, scale, blocks)

  def attention(q: DevBuf, k: DevBuf, v: DevBuf, spans: EncoderSpans[DevBuf], heads: Int, width: Int, scale: Float, out: DevBuf): Unit =
    bindAttention(heads, width, scale)(q, k, v, spans, out)

  /** A direct call may describe disjoint subranges of larger buffers. */
  def direct(q: DevBuf, k: DevBuf, v: DevBuf, texts: Seq[Span], heads: Int, width: Int, scale: Float, out: DevBuf): Unit =
    texts.filter(_.n > 0).foreach { span =>
      val mask = EncoderSpans(Vector(span.copy(row0 = 0)), DevBuf(DevPtr.Null, Some(0L)))
      def first(b: DevBuf) = DevBuf(b.ptr.floats(span.row0.toLong * heads * width), Some(span.n.toLong * heads * width))
      attention(first(q), first(k), first(v), mask, heads, width, scale, first(out))
    }

  def postNorm(x: DevBuf, update: DevBuf, gain: DevWeight, bias: DevWeight, rows: Int, dim: Int, eps: Float, projectionBias: Option[DevWeight]): Unit =
    require(gain.tpe == GgmlType.F32 && bias.tpe == GgmlType.F32, "encoder norm parameters must be F32")
    normalize.launch(rows, 1, 256)(x.ptr, update.ptr, biasPtr(projectionBias), gain.ptr, bias.ptr, dim, eps)

  def activateProduct(up: DevBuf, upBias: Option[DevWeight], gate: Option[DevBuf], gateBias: Option[DevWeight], n: Int, dim: Int,
      fn: Activation, down: DevWeight, out: DevBuf): Unit =
    val elems = n.toLong * dim
    val grid = Kernels.blocks(elems, 256)
    val half = if fast then products.preparedHalf(n, down, out.ptr) else None
    val dst = if half.isDefined then products.halfInput(n, dim) else up.ptr
    val kernel = if half.isDefined then activateHalf else activate
    kernel.launch(grid, 1, 256)(up.ptr, biasPtr(upBias), gate.fold(DevPtr.Null)(_.ptr), biasPtr(gateBias), dst, elems, dim, fn.code)
    half match
      case Some(multiply) => multiply(dst)
      case None => matmul(up, n)(down -> out)

  def pool(x: DevBuf, spans: EncoderSpans[DevBuf], dim: Int, kind: Pooling, out: DevBuf, scratch: DevBuf): Array[Float] =
    require(kind == Pooling.Mean || kind == Pooling.First)
    val bounds = if spans.texts.size == 1 then DevPtr.Null else spans.table.ptr.floats(spans.rows)
    val largest = spans.texts.iterator.map(_.n).max
    val chunk = CudaEncoderOps.poolChunk(kind, largest, spans.texts.size, driver.multiprocessors, kernels.exact || stable)
    val counts = if chunk == 0 then Vector.empty else spans.texts.map(text => Math.ceilDiv(text.n, chunk))
    // Each double partial sum takes two floats of scratch. If the scratch is too short, keep one block per text.
    if chunk == 0 || !scratch.length.exists(_ >= 2L * counts.sum * dim) then
      reduce.launch(spans.texts.size, 1, CudaEncoderOps.PoolThreads)(x.ptr, bounds, out.ptr, dim, spans.rows, if kind == Pooling.Mean then 1 else 0)
    else
      val chunks = counts.sum
      // After the last layer, the attention order table is free. Its entries for the texts hold
      // the number of chunks before each text, which is how the two kernels find a text.
      val offsets = if spans.texts.size == 1 then DevPtr.Null else spans.table.ptr.floats(spans.rows + spans.texts.size + 1)
      if spans.texts.size > 1 then driver.upload(offsets, counts.scanLeft(0)(_ + _).take(counts.size).toArray)
      sumPool.launch(chunks, 1, 256)(x.ptr, bounds, offsets, scratch.ptr, dim, spans.rows, spans.texts.size, chunk)
      finishPool.launch(spans.texts.size, 1, CudaEncoderOps.PoolThreads)(scratch.ptr, bounds, offsets, out.ptr, dim, spans.rows, chunk)
    val result = new Array[Float](Sizes.elements(spans.texts.size, dim))
    driver.download(out.ptr, result)
    result

private[cuda] object CudaEncoderOps:
  /** The two pooling reductions in encoder.cu reserve one double per thread. */
  inline val PoolThreads = 256

  /** The rows of a text that one block of mean pooling sums, or 0 for one block per text. One block
    * reads every row of a text in turn, so long texts are split over blocks, in chunks that depend
    * on the card and the batch. Exact and stable passes keep one block per text, so that a text's
    * mean does not depend on the card or on the other texts in the batch. Splitting pays only
    * when the texts do not already fill the card, so a batch of `texts >= poolWays` keeps one
    * block per text.
    */
  def poolChunk(kind: Pooling, largest: Int, texts: Int, multiprocessors: Int, steady: Boolean): Int =
    val ways = poolWays(multiprocessors)
    if kind != Pooling.Mean || largest <= 64 || steady || texts >= ways then 0
    else Math.clamp(Math.ceilDiv(largest, ways), 16, 256)

  /** The blocks a long text's mean may fill on a card with `multiprocessors` multiprocessors. */
  private[cuda] def poolWays(multiprocessors: Int): Int = Math.clamp(multiprocessors * 2 / 3, 8, 64)

  /** The values that `SCALLAMA_ENCODER_PLAN` accepts for a plan: the complete-pass chooser, or load-time routes. */
  val PlanWays = Array("passes", "calibrated")
  /** Head widths with a tensor-core encoder attention in `attention.cu` under `ENCODER_BATCH`. */
  val TiledWidths: Set[Int] = Set(32) ++ Kernels.BatchHeadWidths
