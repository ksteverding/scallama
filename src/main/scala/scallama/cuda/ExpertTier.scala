package scallama.cuda

/** A fixed allocation shared by layers of one expert size. CPU and CUDA read the same
  * three GGUF matrices. Only the selected GPU slots are copied.
  */
private[cuda] final class ExpertTier(val layers: IndexedSeq[DevExperts], val capacity: Int, base: DevPtr, history: Option[ExpertHistory.Counts] = None):
  def this(layers: IndexedSeq[DevExperts], capacity: Int, memory: DeviceMemory, history: Option[ExpertHistory.Counts]) =
    this(layers, capacity, if capacity > 0 then memory.alloc(capacity * layers.head.slotBytes) else DevPtr.Null, history)
  val bytes = layers.head.slotBytes
  val members = layers.flatMap(s => (0 until s.count).map(e => (s, e)))
  private val offsets = layers.zip(layers.scanLeft(0)(_ + _.count)).toMap
  private val previous = history.flatMap(_.read())
  val restored = previous.isDefined
  val seed = members.indices.sortBy(i => (-previous.fold(0.0)(_.scores(i)), members(i)._2, i)).take(capacity)
  val priorMisses = layers.map(_.used).sum * (1.0 - capacity.toDouble / members.size)
  val heat = ExpertHeat(members.size, seed, ExpertTier.period(layers), previous.map(_.scores))
  private def phase(decoded: Long): Int = ((previous.fold(0)(_.phase) + decoded) % heat.period).toInt
  def completed(decoded: Long): Unit = if phase(decoded) == 0 then heat.age()
  def save(decoded: Long): Unit = history.foreach(_.save(heat.counts, phase(decoded)))

  def at(slot: Int): DevPtr = base + slot * bytes
  def key(set: DevExperts, e: Int): Int = offsets(set) + e
  def find(set: DevExperts, e: Int): Option[DevPtr] = heat.slot(key(set, e)).map(at)

private[cuda] object ExpertTier:
  def period(layers: Seq[DevExperts]): Int = layers.map(s => ExpertHeat.period(s.count, s.used)).max
