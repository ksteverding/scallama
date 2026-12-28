package scallama.backend

import scallama.withValue
import scala.collection.mutable

/** Physical rows of a layer. A store may cross the end of the ring once. */
final case class KvLayer(width: Int, capacity: Int, window: Int):
  def slot(position: Int): Int = if position < capacity then position else position % capacity

  def pieces(position: Int, rows: Int)(use: (Int, Int, Int) => Unit): Unit =
    require(rows <= capacity, s"$rows cache rows exceed capacity $capacity")
    val start = slot(position)
    val first = Math.min(rows, capacity - start)
    use(0, start, first)
    if first < rows then use(first, 0, rows - first)

/** Each local layer holds the union of the windows of a whole batch. This includes all
  * lookahead within a bidirectional span. The context limit and rotary positions stay absolute.
  */
final class KvLayout private (val positions: Int, val layers: IndexedSeq[KvLayer]):
  def checkRange(position: Int, rows: Int): Unit =
    require(position >= 0 && rows >= 0 && position.toLong + rows <= positions, s"$rows KV rows at $position exceed layout of $positions")

  /** First position whose write would overwrite a row of any layer. */
  private[scallama] val firstWrap: Int = layers.foldLeft(positions)((end, layer) => end.min(layer.capacity))
  val compact: Boolean = firstWrap < positions
  private val periods = if compact then layers.iterator.map(_.capacity).filter(_ < positions).toVector.distinct else Vector.empty

  /** At a seam, the next write goes back to slot zero. Advancing the last physical address by
    * one row would point beyond the layer. A decode read ends at that same write, so this also
    * guards the switch from a contiguous read to gathering two pieces.
    */
  private[scallama] def atSeam(position: Int): Boolean =
    position >= firstWrap && periods.exists(position % _ == 0)

  val elements: Long = layers.iterator.map(l => l.capacity.toLong * l.width).foldLeft(0L)(Math.addExact)
  // Once a ring has wrapped, its oldest key is at end - capacity. Resuming needs the
  // window - 1 keys preceding the resume point. A window of one needs none, even after wrapping.
  private val rings = layers.filter(l => l.capacity < positions && l.window > 1).map(l => (l.capacity, l.window)).distinct
  def rewindFloor(end: Int): Int = rings.foldLeft(0) { case (floor, (capacity, window)) =>
    if end <= capacity then floor else Math.max(floor, end - capacity + (window - 1))
  }

  /** The cache on one side of a layer split, retaining global layer indices. */
  private[scallama] def keeping(owns: Int => Boolean): KvLayout =
    KvLayout(positions, layers.indices.map(i => if owns(i) then layers(i) else KvLayer(0, positions, Int.MaxValue)))

  /** Whether a layer holds keys of its own and sees every position without a window. Only such
    * a layer has a pool of pages: a ring holds only the newest rows, and a layer that borrows
    * another's keys holds none.
    */
  def pooled(layer: Int): Boolean =
    layers(layer).width > 0 && layers(layer).window == Int.MaxValue

object KvLayout:
  /** The rows at the beginning of a layer's memory that a larger layout of the same model
    * takes over when `positions` have been written. For a ring this is all of it, because it
    * keeps its size. For a layer that is not a ring it is the rows written so far, which lie
    * in order from the first.
    */
  def kept(old: KvLayer, grown: KvLayer, positions: Int): Int =
    require(grown.width == old.width && grown.capacity >= old.capacity, "a layout grows into one of the same model with more positions")
    if grown.capacity == old.capacity then old.capacity else Math.min(positions, old.capacity)

  def dense(positions: Int, widths: Seq[Int]): KvLayout =
    KvLayout(positions, widths.iterator.map(KvLayer(_, positions, Int.MaxValue)).toVector)

  def windowed(positions: Int, widths: IndexedSeq[Int], windows: IndexedSeq[Int])(writeAhead: Int => Int): KvLayout =
    require(widths.length == windows.length)
    val layers = widths.indices.map { l =>
      val (width, window, rows) = (widths(l), windows(l), writeAhead(l))
      require(window > 0 && rows > 0)
      KvLayer(width, if width == 0 then positions else Math.min(positions.toLong, window.toLong - 1 + rows).toInt, window)
    }
    KvLayout(positions, layers)

/** A cache whose stores report when they can overwrite earlier rows of a ring. */
private[scallama] trait KvWrites:
  final def writing(layer: KvLayer, end: Int): Unit =
    if end > layer.capacity && KvWrites.active.isBound then
      val ends = KvWrites.active.get()
      ends(this) = end.max(ends.getOrElse(this, 0))

private[scallama] object KvWrites:
  private val active = ScopedValue.newInstance[mutable.Map[KvWrites, Int]]()

  private[backend] def tracking: Boolean = active.isBound

  /** Backends that do not report stores conservatively account for the whole planned write. */
  def end(cache: Any, planned: Int): Int = cache match
    case tracked: KvWrites => active.get().getOrElse(tracked, 0)
    case _                 => planned

  def track[A](run: => A): A =
    active.withValue(mutable.Map.empty[KvWrites, Int])(run)
