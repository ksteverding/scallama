package scallama.cpu

import scallama.median
import scallama.gguf.TensorInfo
import scallama.model.DenseDraftCost

/** All three layouts count bytes of the original GGUF. Prepared K rows hold the same
  * integer weights as the Q8 layout reads from the mapping. The choice includes the cost
  * of every other format.
  */
private[scallama] enum DenseLayout(val id: String, val arithmetic: ExpertArithmetic):
  case Float32 extends DenseLayout("float32", ExpertArithmetic.Float32)
  case Q8 extends DenseLayout("q8", ExpertArithmetic.Q8)
  case Prepared extends DenseLayout("prepared", ExpertArithmetic.Q8)

private[scallama] object DenseLayout:
  def overrideFrom(value: Option[String]): Option[DenseLayout] = value.map { id =>
    values.find(_.id == id).getOrElse(throw IllegalArgumentException("SCALLAMA_DENSE_LAYOUT must be float32, q8 or prepared"))
  }

  private val projections = Seq("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    .map(_ + ".weight").zipWithIndex.toMap
  def inOrder(layer: Seq[TensorInfo]): Seq[TensorInfo] = layer.filter(_.shape.length == 2).sortBy { t =>
    (projections.getOrElse(t.name.split("\\.", 3).last, Int.MaxValue), t.name)
  }

  /** Each round gets one vote, measured in time relative to the fastest pass of
    * that round. A slow round cannot dominate, and one outlying observation
    * cannot overturn a median. Exact ties prefer the smaller representation.
    */
  def choose(passes: Map[DenseLayout, Seq[Double]]): DenseLayout =
    val best = passes.values.transpose.map(_.min).toVector
    passes.keys.minBy { layout =>
      (passes(layout).lazyZip(best).map(_ / _).median, passes(layout).median, layout.ordinal)
    }

  // A layout that can still tie on the mixed score gets a width trial.
  // The tie window is a chosen value, not a measured one.
  private inline val TieFactor = 1.02

  /** Accept up to 2% more time in the first measure for a clear gain of at least 10%
    * in the other one. When both estimates are equal, use the fixed layout order.
    */
  private def rank(primary: Map[DenseLayout, Double], other: DenseLayout => Double): DenseLayout =
    val best = primary.keys.minBy(l => (primary(l), l.ordinal))
    val close = primary.keys.filter(l => primary(l) <= TieFactor * primary(best))
    val next = close.minBy(l => (other(l), primary(l), l.ordinal))
    if other(next) <= 0.90 * other(best) then next else best

  private def mixed(one: Double, eight: Double) = (5 * one + eight / DenseTrial.BatchRows) / 6
  /** Keep close single-row contenders for draft pricing. When the loss is wide, even free
    * prompt rows must bring the candidate within the mixed score's tie window.
    */
  def tryWidths(one: Double, other: Double, eight: Double): Boolean =
    one <= 1.25 * other || mixed(one, 0) <= TieFactor * mixed(other, eight)

  /** The score counts five generated single rows for each prompt row, with the prompt priced
    * per row of an eight-row pass.
    */
  def plain(times: Map[DenseLayout, DenseTimes]): DenseLayout =
    def prompt(l: DenseLayout) = times(l)(DenseTrial.BatchRows) / DenseTrial.BatchRows
    rank(times.map((l, t) => l -> mixed(t.one, t(DenseTrial.BatchRows))), prompt)

  def drafting(costs: Map[DenseLayout, DenseDraftCost], limit: Int): DenseLayout =
    rank(costs.map((l, c) => l -> c.perToken(c.bestWidth(limit))), l => costs(l).paired)

  /** Headroom includes the prefix, KV cache and scratch that still have to be made resident.
    * Leave a tenth of the available memory, or 256 MiB if that is more, for the JVM and other work.
    */
  final case class Room(available: Option[Long], required: Long):
    private val margin = available.fold(0L)(a => (a / 10).max(256L << 20))
    def fits(extra: Long): Boolean = available.exists(a => extra <= a - margin - required)
    def shortage(extra: Long): String = available.fold("available host RAM unknown") { a =>
      f"${extra / 1e9}%.2f GB copy + ${required / 1e9}%.2f GB host budget + ${margin / 1e9}%.2f GB margin exceeds ${a / 1e9}%.2f GB available"
    }
