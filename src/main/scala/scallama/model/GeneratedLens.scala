package scallama.model

import scallama.{ResponseMemory, ResponsePart, Top}
import scala.collection.mutable

/** States of one pass. A stream reads just one row, reusing the same arrays at each step.
  * The logits passed to `read` belong to the projection and are overwritten on the next row.
  */
private[model] final class LensPass(model: Transformer, taps: IndexedSeq[LensTap], matrices: Option[JacobianLens]):
  import model.{backend, config, results}
  import config.{dim, vocabSize}
  private lazy val states = taps.map(_ => new Array[Float](dim))
  private lazy val row = new Array[Float](vocabSize)

  def capture(offset: Int, residuals: Option[LensResiduals.Observe]): Int => Unit =
    val at = if offset == 0 then taps else taps.map(t => t.copy(row = t.row + offset))
    layer => Lens.readLayer(model.stack, model.layerPass.x, layer, config, model.maxBatch, at, states, residuals)

  def project[A](read: (LensTap, Array[Float]) => A): Vector[A] =
    matrices.foreach(_.carry(backend, states, taps, onHost = model.placement.isDefined || backend.expertCache.exists(_.awayBytes > 0L)))
    Lens.groups(taps, config.layers - 1).flatMap { group =>
      backend.write(results.last, if group.length == 1 then states(group.head) else group.toArray.flatMap(states(_)), group.length * dim)
      results.projectLast(group.length)
      group.indices.map { i =>
        backend.read(results.logits, i * vocabSize, row)
        read(taps(group(i)), row)
      }
    }.toVector

/** Owned by one job on the scheduler thread. The sampling pass captures the states, then the
  * chosen token can be ranked while projecting them. Only accepted tokens reach `accept`.
  */
private[scallama] final class GeneratedLens(model: Transformer, plan: LensPlan, repeat: Int):
  private val memory = ResponseMemory.current
  private val mask = plan.keep.map(keep => Array.tabulate(model.config.vocabSize)(keep))
  private val watcher = Option.when(plan.watch.nonEmpty)(LensWatch.Collector(plan.watch, plan.within, mask))
  private val last = model.config.layers - 1
  private val reuse = plan.taps.last.layer == last && plan.matrices.flatMap(_.matrix(last)).isEmpty
  private val taps = if reuse then plan.taps.init else plan.taps
  private val pass = LensPass(model, taps.map(_.copy(row = 0)), plan.matrices)
  private val kept = Vector.newBuilder[LensCell]
  private val pending = mutable.ArrayDeque.empty[LensReading]

  def capture(row: Int): Int => Unit = pass.capture(row, None)

  def accept(index: Int, token: Int, scores: Array[Float] | Top, silent: Boolean): Unit =
    val position = plan.promptLength + index
    if index < repeat then memory.foreach(_.charge(ResponseMemory.TokenEntry * plan.taps.length * (plan.top + 1)))
    def cell(tap: LensTap, logits: Array[Float]): LensCell =
      watcher.foreach(_.observe(tap.layer, position, logits))
      val top = mask.fold(Lens.top(logits, plan.top))(allowed => Lens.top(logits, plan.top, allowed(_)))
      val rank = Option.when(mask.forall(_(token)))(Lens.rank(logits, token, mask))
      LensCell(tap.layer, position - 1, top, rank)
    model.results.invalidate()
    val earlier = pass.project(cell)
    val cells = if !reuse then earlier else scores match
      case own: Array[Float] => earlier :+ cell(plan.taps.last, own)
      case _ => throw IllegalStateException("the lens needs every score of the last layer")
    if index < repeat then kept ++= cells
    val reading = LensReading(Nil, cells, Nil, Some(Seq(token)), watcher.map(_.at(position)), mask.isDefined)
    memory.foreach(_.charge(reading.watch.iterator.flatMap(_.findings).map(_.hits.size * ResponsePart.TokenOverhead).sum))
    if !silent then
      memory.foreach(_.charge(GeneratedLens.buffered(reading)))
      pending += reading

  def waiting: Boolean = pending.nonEmpty
  def drain(): Seq[LensReading] = pending.removeAll().toVector

  def finish(tokens: Seq[Int], reply: String): LensReading =
    val report = watcher.map { collector =>
      val prompt = plan.inputs.toSeq.flatMap(_.fold(Option(_))((_, _) => None))
      val whole = collector.finish(prompt, None, plan.watchText)
      LensWatch.withReply(whole, reply).copy(sampled = plan.watchText.map(_.decode(tokens)))
    }
    LensReading(Nil, kept.result().sortBy(c => (c.layer, c.position)), Nil, Some(tokens.take(repeat)), report, mask.isDefined)

private[scallama] object GeneratedLens:
  /** Held while a position waits for its text. The finish grid has its own claim. */
  def buffered(reading: LensReading): Long =
    val cells = reading.cells.iterator.map(_.top.size + 1L).sum
    val watch = reading.watch.iterator.flatMap(_.findings).map(_.hits.size + 1L).sum
    ResponseMemory.TokenEntry * (cells + watch)
