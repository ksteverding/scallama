package scallama.cuda

import java.nio.file.{Files, Path}
import scallama.backend.{Heads, KvPages, PagedQ8Tuning}
import scala.collection.mutable
import scala.util.Try

/** A separate atomic record per active width and visible-history band. Tuning two
  * workloads in different processes must not overwrite the other workload's result.
  *
  * @param byTable whether heads of a width are read through the tables in any case
  *                (`Kernels.q8KeyHeads`): a model with such heads has nothing to choose, and
  *                heads of another width beside them gather (a trial holds every layer to
  *                one route, which such a model does not take)
  */
private[cuda] final class PagedQ8(kept: Kept, kernels: String, device: String, byTable: Int => Boolean = _ => false) extends PagedQ8Tuning:
  private val files = mutable.Map.empty[(Int, Int), String]
  private val selected = mutable.Map.empty[Int, mutable.Set[Int]]

  def settled(widths: Seq[Int]): Boolean = widths.exists(byTable)

  def configure(model: Path, heads: Seq[Heads], slots: Int, positions: Int): Unit =
    files.clear()
    selected.clear()
    if !settled(heads.map(_.headDim)) && slots > 1 && positions > KvPages.BlockSize && heads.nonEmpty && heads.forall(h => Kernels.Q8HeadDims(h.headDim)) then
      val key = Try(Kept.key("paged-q8-v2", kernels, device, model.toRealPath().toString, Files.size(model).toString,
        Files.getLastModifiedTime(model).toString)).toOption
      for
        prefix <- key
        rows <- 2 to slots
        lower <- Iterator.iterate(KvPages.BlockSize.toLong)(_ * 2).takeWhile(_ < positions)
      do
        val file = s"$prefix-$rows-$lower"
        files((rows, lower.toInt)) = file
        if kept.text("paged-q8", file).flatMap(PagedQ8.saved).contains(true) then selected.getOrElseUpdate(rows, mutable.Set.empty) += lower.toInt

  def hasDirect(rows: Int): Boolean = selected.get(rows).exists(_.nonEmpty)
  def direct(rows: Int, lower: Int): Boolean = selected.get(rows).exists(_.contains(lower))

  /** Trial changes are in memory. Only the final decision is published for serving. */
  def select(rows: Int, reach: Int, direct: Boolean, keep: Boolean): Boolean =
    val lower = PagedQ8.lowerBound(reach)
    files.get((rows, lower)).exists { file =>
      val bands = selected.getOrElseUpdate(rows, mutable.Set.empty)
      if direct then bands += lower else bands -= lower
      val way = if direct then PagedQ8.Direct else PagedQ8.Gather
      if keep then kept.keep("paged-q8", file, way)
      !keep || kept.text("paged-q8", file).flatMap(PagedQ8.saved).contains(direct)
    }

private[scallama] object PagedQ8:
  val Direct = "direct"
  val Gather = "gather"

  /** The route a saved record names, if it is one of the two words whole. Anything else is no
    * record: a damaged or hand-edited file must not choose a route.
    */
  def saved(text: String): Option[Boolean] = text match
    case Direct => Some(true)
    case Gather => Some(false)
    case _      => None

  /** A visible history in (lower, 2 * lower], in tokens. */
  def lowerBound(reach: Int): Int = Integer.highestOneBit(reach - 1)
