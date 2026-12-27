package scallama

import scallama.backend.{Backend, KvLayout, LogScale, RelativeHeads, Span}
import scala.util.Random

/** The attention of a looped layer (`LoopOps.attend`) with heads as Inkling 2 Mini has them,
  * on made-up rows over a long cache. The tiny model's heads are 16 wide and see 8 positions,
  * and a card has kernels of its own by the width of a head, by the number of rows and by how
  * far they read (`cuda.LoopAttention`), most of which the tiny model does not reach. What a
  * backend gives is held against what the processor gives (`CpuLoop.attend`, the family's
  * referee) for the same reading.
  *
  * Keys and values are whole 128ths below 16, which a cache of halves holds as they are.
  */
final class LoopAttentionChecks[B <: Backend & Singleton](val backend: B):
  import LoopAttentionChecks.*
  import backend.Buf
  private val ops = backend.loopOps.getOrElse(throw AssertionError(s"${backend.name} has no operations for a looped model"))

  private def buf(values: Array[Float]): Buf =
    val held = backend.alloc(values.length)
    backend.write(held, values, values.length)
    held

  /** The cache of a sequence that reaches the last row of `reading`, stored a batch at a time. */
  private def stored(reading: Reading): backend.KvCache =
    val positions = reading.pos0 + reading.rows
    val batch     = reading.ring.getOrElse(1024)
    val layout    = reading.ring.fold(KvLayout.dense(positions, Seq(KvDim)))(ahead => KvLayout.windowed(positions, IndexedSeq(KvDim), IndexedSeq(Window))(_ => ahead))
    val cache     = backend.kvCache(layout)
    val (keys, values) = (backend.alloc(batch * KvDim), backend.alloc(batch * KvDim))
    for from <- 0 until positions by batch do
      val n = Math.min(batch, positions - from)
      backend.write(keys, LoopAttentionChecks.stored(from, n, 2 * reading.seed + 1, 2f), n * KvDim)
      backend.write(values, LoopAttentionChecks.stored(from, n, 2 * reading.seed + 2, 1f), n * KvDim)
      backend.kvStore(cache, 0, Span(0, n, from), keys, values)
    cache

  /** What the rows of `reading` attend, after the positions before them and their own were stored a batch at a time. */
  def attended(reading: Reading): Array[Float] = attended(Seq(reading))

  /** What the rows of `readings` attend in one pass, each on a cache of its own: requests side by side, in the order
    * given. A row's queries, numbers and sink are those it has when its reading is attended alone.
    */
  def attended(readings: Seq[Reading]): Array[Float] = attended(readings, stepwise = false)

  /** What the rows of `reading` attend one after the other, as a plain step takes each. */
  def written(reading: Reading): Array[Float] = attended(Seq(reading), stepwise = true)

  private def attended(readings: Seq[Reading], stepwise: Boolean): Array[Float] =
    require(readings.map(_.shape).distinct.sizeIs == 1, "the rows of a pass are read by one layer")
    val caches   = readings.map(stored)
    val rows     = readings.map(_.rows).sum
    def all(each: Int, seed: Int, scale: Float) = buf(readings.flatMap(r => Fixtures.randomVector(r.rows * Heads * each, seed, scale)).toArray)
    val (q, relative, sinks) = (all(HeadDim, 3, 2f), all(Numbers, 4, 2f), all(1, 5, 1f))
    val bias     = backend.weight(Fixtures.f32Tensor("bias", Extent, Numbers, Fixtures.randomVector(Extent * Numbers, 6, 0.5f)))
    val out      = backend.alloc(rows * Heads * HeadDim)
    val spans    = readings.zip(readings.scanLeft(0)(_ + _.rows)).map((reading, row0) => Span(row0, reading.rows, reading.pos0))
    if stepwise then
      for (cache, span) <- caches.zip(spans); row <- 0 until span.n do
        ops.attend(q, relative, sinks, Seq(cache -> Span(span.row0 + row, 1, span.pos0 + row)), 0, readings.head.shape, bias, out)
    else ops.attend(q, relative, sinks, caches.zip(spans), 0, readings.head.shape, bias, out)
    val found = new Array[Float](rows * Heads * HeadDim)
    backend.read(out, 0, found)
    found

object LoopAttentionChecks:
  // 24 query heads on 8 key heads of 128, 16 numbers for 1,024 distances, a window of 1,024 positions.
  val Heads   = 24
  val KvHeads = 8
  val HeadDim = 128
  val Numbers = 16
  val Extent  = 1024
  val Window  = 1024
  val KvDim: Int = KvHeads * HeadDim

  /** Rows of a sequence from position `pos0` on, read in one pass.
    *
    * @param windowed whether the layer sees `Window` positions, or all of them with scores that grow from position 8,192 on
    * @param ring     the rows a batch writes ahead in a cache that keeps a window's positions and these, where the cache is such a ring
    */
  final case class Reading(name: String, windowed: Boolean, rows: Int, pos0: Int, ring: Option[Int] = None, seed: Int = 0):
    def shape: RelativeHeads =
      if windowed then RelativeHeads(Heads, KvHeads, HeadDim, Numbers, Window, Window, None)
      else RelativeHeads(Heads, KvHeads, HeadDim, Numbers, Extent, Int.MaxValue, Some(LogScale(8192, 0.1f)))

  val readings: Seq[Reading] = Seq(
    Reading("a written token under a window, 3,000 positions on", windowed = true, 1, 3000),
    Reading("a written token over 9,000 positions", windowed = false, 1, 9000),
    Reading("a written token under a window among its first positions", windowed = true, 1, 40),
    Reading("five rows across the position where the scores begin to grow", windowed = false, 5, 8189),
    Reading("fifteen rows under a window", windowed = true, 15, 2000),
    Reading("a prompt's first 300 rows under a window", windowed = true, 300, 0),
    Reading("a hundred rows under a window, 2,000 positions on", windowed = true, 100, 2000),
    Reading("forty rows across the position where the scores begin to grow", windowed = false, 40, 8180),
    Reading("sixteen rows over 3,000 positions", windowed = false, 16, 3000),
    Reading("a written token in a ring of a window's positions", windowed = true, 1, 3000, Some(64)),
    Reading("forty rows in a ring of a window's positions", windowed = true, 40, 3000, Some(64)),
  )

  /** Checks of drafted tokens, among them some whose rows are not all cut into as many slices. */
  val drafted: Seq[Reading] = Seq(
    Reading("eight drafted rows under a window", windowed = true, 8, 3000),
    Reading("eight drafted rows in a ring of a window's positions", windowed = true, 8, 3000, Some(64)),
    Reading("eight drafted rows where the slices double", windowed = true, 8, 1019),
    Reading("four drafted rows where the first slices are cut", windowed = false, 4, 125),
    Reading("fifteen drafted rows over 9,000 positions", windowed = false, 15, 9000))

  /** Requests side by side in one pass: their rows are read on the cache of each. */
  val sideBySide: Seq[(String, Seq[Reading])] = Seq(
    // The third position is fewer than the slices of the launch, which the request 3,000 positions on has it cut into.
    "five requests that write under a window, one of them three rows, one at its third position and one in a ring" -> Seq(
      Reading("a written token under a window, 3,000 positions on", windowed = true, 1, 3000),
      Reading("a written token under a window among its first positions", windowed = true, 1, 40),
      Reading("three rows under a window, 700 positions on", windowed = true, 3, 700),
      Reading("a written token at its third position", windowed = true, 1, 2),
      Reading("a written token in a ring of a window's positions", windowed = true, 1, 3000, Some(64))),
    "three requests that write over all their positions" -> Seq(
      Reading("a written token over 9,000 positions", windowed = false, 1, 9000),
      Reading("five rows across the position where the scores begin to grow", windowed = false, 5, 8189),
      Reading("a written token over 100 positions", windowed = false, 1, 100)),
    "a prompt's piece beside two requests that write" -> Seq(
      Reading("a written token under a window, 3,000 positions on", windowed = true, 1, 3000),
      Reading("a hundred rows under a window, 2,000 positions on", windowed = true, 100, 2000),
      Reading("a written token under a window among its first positions", windowed = true, 1, 40)),
    "one long request beside three short ones over all their positions" -> Seq(
      Reading("a written token over 9,000 positions", windowed = false, 1, 9000),
      Reading("a written token over 200 positions", windowed = false, 1, 200),
      Reading("a written token over 200 positions", windowed = false, 1, 200),
      Reading("a written token over 200 positions", windowed = false, 1, 200)),
  ).map { (name, side) =>
    // Even requests of equal length have distinct histories when read alone on the processor.
    name -> side.zipWithIndex.map((reading, i) => reading.copy(seed = i))
  }

  /** Keys or values of `n` positions from `from` on, the same whatever batch they are stored with. */
  private def stored(from: Int, n: Int, what: Int, scale: Float): Array[Float] =
    Array.tabulate(n) { i =>
      val random = Random(1000003L * (from + i) + what)
      Array.fill(KvDim)(Math.clamp(Math.round(random.nextGaussian() * scale * 128).toFloat / 128f, -15.5f, 15.5f))
    }.flatten
