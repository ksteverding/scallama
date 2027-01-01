package scallama.backend

import scallama.Sizes
import scallama.model.Pooling

/** Offsets in the packed pass's workspace, each on a 256-byte boundary. */
private[scallama] final class EncoderLayout(val rows: Int, val sentences: Int, dim: Int, hidden: Int, gated: Boolean):
  private def matrix(width: Int) = Math.multiplyExact(rows, width)
  val x = EncoderRegion(0, matrix(dim))
  val q = x.after(x.size)
  val k = q.after(x.size)
  val v = k.after(x.size)
  val mixed = v.after(x.size)
  val projected = mixed.after(x.size)
  val up = projected.after(matrix(hidden))
  val fused = up.after(if gated then Math.multiplyExact(3, x.size) else 0)
  val gate = fused.after(if gated then up.size else 0)
  val mask = gate.after(Math.addExact(rows, Math.addExact(Math.multiplyExact(2, sentences), 1)))
  val pooled = mask.after(Math.multiplyExact(sentences, dim))
  val bytes = (pooled.offset + pooled.size) * 4

private[scallama] final case class EncoderRegion(offset: Long, size: Int):
  def after(count: Int): EncoderRegion = EncoderRegion(scallama.Sizes.aligned(Math.addExact(offset, size), 64L), count)

/** Attention processes sentences with the same number of query tiles together. Only the
  * index table changes order. All activations and pooled results stay in request order.
  */
private[scallama] final case class EncoderSpans[B](texts: IndexedSeq[Span], table: B):
  val rows: Int = texts.last.row0 + texts.last.n
  private lazy val byTiles = texts.indices.groupBy(i => Math.ceilDiv(texts(i).n, EncoderSpans.Tile)).toVector.sortBy(_._1)
  lazy val order: Seq[Int] = byTiles.flatMap(_._2)
  lazy val groups: Seq[EncoderSpans.Group] =
    if texts.size == 1 then Seq(EncoderSpans.Group(Math.ceilDiv(rows, EncoderSpans.Tile), 0, 1))
    else
      val offsets = byTiles.scanLeft(0)((first, group) => first + group._2.size)
      byTiles.zip(offsets).map { case ((tiles, ids), first) => EncoderSpans.Group(tiles, first, ids.size) }

private[scallama] object EncoderSpans:
  val Tile = 16 // query rows per warp of the tensor-core product
  final case class Group(tiles: Int, first: Int, count: Int)

private[scallama] trait EncoderOps[B, W]:
  def fullScratch[A](layout: EncoderLayout)(run: (EncoderRegion => B) => A): A = scratch(layout)(run)
  type Attend = (B, B, B, EncoderSpans[B], B) => Unit
  def bindAttention(heads: Int, width: Int, scale: Float): Attend =
    (q, k, v, spans, out) => attention(q, k, v, spans, heads, width, scale, out)
  def calibrate(groups: Seq[Seq[W]], rows: Int, measuring: MeasureMode): Unit = ()
  /** Wait for submitted kernels when deciding whether another layer fits the startup time budget. */
  def synchronize(): Unit = ()
  def budget: Option[Long]
  def scratch[A](layout: EncoderLayout)(run: (EncoderRegion => B) => A): A
  def prepare(spans: EncoderSpans[B]): Unit
  def matmul(x: B, rows: Int)(products: (W, B)*): Unit
  def splitRotary(packed: B, q: B, k: B, v: B, spans: EncoderSpans[B], heads: Int, width: Int, rotation: Rotation): Unit
  def attention(q: B, k: B, v: B, spans: EncoderSpans[B], heads: Int, width: Int, scale: Float, out: B): Unit
  def postNorm(x: B, update: B, gain: W, bias: W, rows: Int, dim: Int, eps: Float, projectionBias: Option[W] = None): Unit
  def activateProduct(up: B, upBias: Option[W], gate: Option[B], gateBias: Option[W], n: Int, dim: Int, fn: Activation, down: W, out: B): Unit
  /** The mean (or the first row) of every text, brought to length one. A GPU may split a long
    * text's rows over blocks. It writes the chunk partials into `scratch` and the chunk offsets
    * over the order entries at the end of `spans.table`; both come back changed.
    */
  def pool(x: B, spans: EncoderSpans[B], dim: Int, kind: Pooling, out: B, scratch: B): Array[Float]

private[scallama] object EncoderOps:
  def reference(b: Backend): EncoderOps[b.Buf, b.Weight] = new EncoderOps[b.Buf, b.Weight]:
    def budget: Option[Long] = b.deviceMemory.map(_.free / 2)
    def scratch[A](layout: EncoderLayout)(run: (EncoderRegion => b.Buf) => A): A = run(r => b.alloc(r.size))
    def prepare(spans: EncoderSpans[b.Buf]): Unit = ()
    def matmul(x: b.Buf, rows: Int)(products: (b.Weight, b.Buf)*): Unit = b.matmul(x, rows)(products*)
    def splitRotary(packed: b.Buf, q: b.Buf, k: b.Buf, v: b.Buf, spans: EncoderSpans[b.Buf], heads: Int, width: Int, rotation: Rotation): Unit =
      val dim = heads * width
      Seq(q, k, v).zipWithIndex.foreach((dst, i) => b.columns(packed, spans.rows, 3 * dim, i * dim, dim, dst))
      for span <- spans.texts; buf <- Seq(q, k) do b.rope(buf, span, heads, width, rotation.frequencies, rotation.pairing)
    def attention(q: b.Buf, k: b.Buf, v: b.Buf, spans: EncoderSpans[b.Buf], heads: Int, width: Int, scale: Float, out: b.Buf): Unit =
      b.encoderAttention(q, k, v, spans.texts, heads, width, scale, out)
    def postNorm(x: b.Buf, update: b.Buf, gain: b.Weight, bias: b.Weight, rows: Int, dim: Int, eps: Float, projectionBias: Option[b.Weight]): Unit =
      projectionBias.foreach(b.addBias(update, _, rows, dim))
      b.add(x, update, rows * dim)
      b.layerNorm(x, gain, bias, rows, dim, eps, x)
    def activateProduct(up: b.Buf, upBias: Option[b.Weight], gate: Option[b.Buf], gateBias: Option[b.Weight], n: Int, dim: Int,
        fn: Activation, down: b.Weight, out: b.Buf): Unit =
      upBias.foreach(b.addBias(up, _, n, dim))
      gate match
        case Some(g) =>
          gateBias.foreach(b.addBias(g, _, n, dim))
          b.gatedMatmul(g, up, n, dim, fn)(down -> out)
        case None =>
          b.activate(up, n * dim, fn)
          b.matmul(up, n)(down -> out)
    def pool(x: b.Buf, spans: EncoderSpans[b.Buf], dim: Int, kind: Pooling, out: b.Buf, scratch: b.Buf): Array[Float] =
      spans.texts.iterator.flatMap { span =>
        val rows = if kind == Pooling.First then 1 else span.n
        val states = new Array[Float](Sizes.elements(rows, dim))
        b.read(x, span.row0 * dim, states)
        kind(states, dim)
      }.toArray
