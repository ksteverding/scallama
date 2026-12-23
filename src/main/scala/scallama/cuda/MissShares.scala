package scallama.cuda

/** How the experts that a decode pass misses in one layer are shared out: the link brings
  * some to the card, to stay there, while the processor computes the others. Both work at
  * the same time, so the best division is the one where they end together. It follows from
  * what the load trials measured of this host, corrected by how long the shares really take.
  *
  * @param start  nanoseconds a job of the processor takes beside its slots
  * @param slot   nanoseconds it takes for a slot
  * @param upload nanoseconds an expert takes to the card
  * @param more   nanoseconds each expert after the first adds: its pieces follow on those before
  */
private[cuda] final class MissShares(start: Double, slot: Double, upload: Double, more: Double):
  import MissShares.*
  val processor = Pace()
  val link      = Pace()

  def onProcessor(slots: Int): Double = if slots == 0 then 0.0 else start + slot * slots
  def onLink(experts: Int): Double = if experts == 0 then 0.0 else upload + more * (experts - 1)

  /** How many of the missing experts go to the card, given how often the pass uses each, the
    * ones to keep first. Of two divisions that end together the one that brings more is
    * taken: an expert that comes stays for the passes after this one.
    */
  def uploads(uses: Seq[Int]): Int =
    val left  = uses.scanRight(0)(_ + _)
    val times = left.indices.map(a => link(onLink(a)).max(processor(onProcessor(left(a)))))
    times.lastIndexWhere(_ <= times.min)

private[cuda] object MissShares:
  /** @param alone nanoseconds of an upload of one expert
    * @param each  what an upload of `several` took, for each of them
    */
  def timed(start: Double, slot: Double, alone: Double, each: Double, several: Int): MissShares =
    MissShares(start, slot, alone, ((several * each - alone) / (several - 1)).max(0.0))

  /** The ratio of what a kind of work takes to what was expected, over its last few dozen times. */
  final class Pace:
    private var ratio = 1.0
    def apply(expected: Double): Double = expected * ratio
    def took(expected: Double, nanos: Long): Unit =
      if expected > 0 then ratio += (nanos / expected - ratio).min(Most) * Weight

  private val Weight = 1.0 / 32
  /** One wait for another program must not decide the next hundred passes. */
  private val Most = 4.0
