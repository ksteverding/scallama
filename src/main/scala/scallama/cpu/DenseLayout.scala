package scallama.cpu

import scallama.median
import scallama.gguf.TensorInfo
import scallama.model.DenseDraftCost

/** All three layouts count original GGUF bytes. Prepared K rows contain the same
  * integer weights as mapped Q8. The choice includes the cost of every other format.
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

  /** Give each round one vote in time units relative to that round's fastest
    * pass. A slow round cannot dominate, and a single outlying observation
    * cannot overturn a median. Exact ties prefer the smaller representation.
    */
  def choose(passes: Map[DenseLayout, Seq[Double]]): DenseLayout =
    val best = passes.values.transpose.map(_.min).toVector
    passes.keys.minBy { layout =>
      (passes(layout).lazyZip(best).map(_ / _).median, passes(layout).median, layout.ordinal)
    }

  // A layout that can still tie on the mixed score deserves a width trial.
  // The tie window is chosen, not measured.
  private inline val TieFactor = 1.02

  /** Spend up to 2% of the work estimate for a clear (at least 10%) gain on
    * the other measure. Use stable layout order when both estimates are equal.
    */
  private def rank(primary: Map[DenseLayout, Double], other: DenseLayout => Double): DenseLayout =
    val best = primary.keys.minBy(l => (primary(l), l.ordinal))
    val close = primary.keys.filter(l => primary(l) <= TieFactor * primary(best))
    val next = close.minBy(l => (other(l), primary(l), l.ordinal))
    if other(next) <= 0.90 * other(best) then next else best

  private def mixed(one: Double, eight: Double) = (5 * one + eight / DenseTrial.Burst) / 6
  /** Keep close singleton contenders for draft pricing. For a wide loss, even free
    * prompt rows must bring the candidate within the mixed score's tie window.
    */
  def tryWidths(one: Double, other: Double, eight: Double): Boolean =
    one <= 1.25 * other || mixed(one, 0) <= TieFactor * mixed(other, eight)

  /** Five generated singletons per prompt row, with the prompt priced per row of an eight-row pass. */
  def plain(times: Map[DenseLayout, DenseTimes]): DenseLayout =
    def prompt(l: DenseLayout) = times(l)(DenseTrial.Burst) / DenseTrial.Burst
    rank(times.map((l, t) => l -> mixed(t.one, t(DenseTrial.Burst))), prompt)

  def drafting(costs: Map[DenseLayout, DenseDraftCost], limit: Int): DenseLayout =
    rank(costs.map((l, c) => l -> c.perToken(c.bestWidth(limit))), l => costs(l).paired)

  /** Headroom includes the prefix, KV and scratch still to be made resident.
    * Leave a tenth of available memory, or 256 MiB, for the JVM and other work.
    */
  final case class Room(available: Option[Long], required: Long):
    private val margin = available.fold(0L)(a => (a / 10).max(256L << 20))
    def fits(extra: Long): Boolean = available.exists(a => extra <= a - margin - required)
    def shortage(extra: Long): String = available.fold("available host RAM unknown") { a =>
      f"${extra / 1e9}%.2f GB copy + ${required / 1e9}%.2f GB host budget + ${margin / 1e9}%.2f GB margin exceeds ${a / 1e9}%.2f GB available"
    }
