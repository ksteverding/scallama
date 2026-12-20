package scallama

import scallama.backend.{CpuBatch, HeapMemory}
import scallama.model.ModelConfig

private[scallama] object EmbeddingLimits:
  val Items = 2048
  val Tokens = 300000L

  final case class Exceeded(reason: Rejection) extends RuntimeException(reason.message)

  /** Peak host storage, including staging and a CPU scratch replay. Whole-text
    * Gemma retains embedded/residual arrays, projected states and one KV plane per live owner.
    */
  def forModel(config: ModelConfig): Workspace =
    val d = config.dim.toLong
    if config.architecture.textEncoder then
      val gated = config.architecture == model.Architecture.NomicBert
      val activations = 4 * ((if gated then 11 else 8) * d + config.ffnDim.toLong * (if gated then 2 else 1) + 4)
      Workspace(activations, CpuBatch.scratchBytes(_, config.heads, config.dim, config.ffnDim))
    else if config.wholeText then
      val owners = config.attention.indices.filter(config.attention(_).borrowed.isEmpty)
      val borrowed = config.attention.flatMap(_.borrowed).toSet
      val widths = config.kvWidths
      val planes = owners.groupBy(i => (widths(i), Option.when(borrowed(i))(i))).keysIterator.map(_._1.toLong).sum
      Workspace(4 * (d * (if config.perLayerInput.nonEmpty then 2 else 1) + 2L * config.projected.getOrElse(config.dim) + 2 * planes))
    else Workspace(4 * (d + config.projected.getOrElse(config.dim)))

  final class Workspace(perRow: Long, scratch: Int => Long = _ => 0L):
    private def remaining(room: Long, rows: Int, outputs: Long): Long =
      if room <= outputs then 0L else (room - outputs - scratch(rows)).max(0L)

    def fits(room: Long, rows: Int, outputs: Long = 0L): Boolean =
      outputs <= room && rows <= remaining(room, rows, outputs) / perRow

    def check(rows: Int, heap: HeapMemory = HeapMemory.live, outputs: Long = 0L): Either[Rejection, Unit] =
      val room = heap.available(fits(_, rows, outputs))
      Either.cond(fits(room, rows, outputs), (), Rejection.Budget(s"embedding of $rows rows exceeds the host workspace budget of ${remaining(room, rows, outputs)} bytes after outputs and temporary storage"))
