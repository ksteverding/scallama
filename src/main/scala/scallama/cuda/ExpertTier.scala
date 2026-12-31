package scallama.cuda

/** A fixed allocation shared by layers of one expert size, plus the expert slots lent to them
  * next to it (`ExpertLending`). The CPU and the GPU read the same GGUF matrices. Only the
  * selected experts are copied into the expert slots on the GPU.
  */
private[cuda] final class ExpertTier(val layers: IndexedSeq[DevExperts], val capacity: Int, base: DevPtr, history: Option[ExpertHistory.Counts] = None) extends ExpertLending.Borrower:
  def this(layers: IndexedSeq[DevExperts], capacity: Int, memory: DeviceMemory, history: Option[ExpertHistory.Counts]) =
    this(layers, capacity, if capacity > 0 then memory.alloc(capacity * layers.head.slotBytes) else DevPtr.Null, history)
  val bytes = layers.head.slotBytes
  val members = layers.flatMap(s => (0 until s.count).map(e => (s, e)))
  private val offsets = layers.zip(layers.scanLeft(0)(_ + _.count)).toMap
  private val previous = history.flatMap(_.read())
  val restored = previous.isDefined
  private val order = members.indices.sortBy(i => (-previous.fold(0.0)(_.scores(i)), members(i)._2, i))
  val seed = order.take(capacity)
  val heat = ExpertUses(members.size, seed, ExpertTier.period(layers), previous.map(_.scores))
  private def phase(decoded: Long): Int = ((previous.fold(0)(_.phase) + decoded) % heat.period).toInt
  def completed(decoded: Long): Unit = if phase(decoded) == 0 then heat.age()
  def save(decoded: Long): Unit = history.foreach(_.save(heat.counts, phase(decoded)))

  private val lent = ExpertLending.Slots(capacity)
  def experts: Int = members.size
  def lentSlots: Int = lent.size
  def slots: Int = capacity + lentSlots
  def priorMisses: Double = layers.map(_.used).sum * (1.0 - slots.toDouble / members.size)

  def lend(at: DevPtr): Unit = heat.widen(lent.add(at))

  /** Uploads the most used experts that are not resident into the expert slots that wait for one. */
  def fill(upload: Seq[ExpertUploads.Item] => Unit): Int = heat.fill(order)(some => upload(some.map { (id, slot) =>
    val (set, e) = members(id)
    ExpertUploads.Item(set, e, at(slot))
  }))

  /** Whether the expert slot is one of the pool's own or is still lent. */
  def has(slot: Int): Boolean = slot < capacity || lent.has(slot)

  def lentAt(places: Set[DevPtr]): Set[Int] = lent.among(places)
  /** Gives the expert slots `gone` back. Their experts take the slots of less used experts that stay. */
  def leave(gone: Set[Int])(move: (DevPtr, DevPtr) => Unit): Unit =
    try heat.retire(gone)((from, to) => move(at(from), at(to)))
    finally lent.remove(gone)

  def at(slot: Int): DevPtr = if slot < capacity then base + slot * bytes else lent.at(slot)
  def key(set: DevExperts, e: Int): Int = offsets(set) + e
  def find(set: DevExperts, e: Int): Option[DevPtr] = heat.slot(key(set, e)).map(at)

private[cuda] object ExpertTier:
  def period(layers: Seq[DevExperts]): Int = layers.map(s => ExpertUses.period(s.count, s.used)).max
