package scallama

import java.util.LinkedHashMap

/** A cache that keeps what was used most recently, within a budget. When adding an entry takes
  * the total cost over the budget, the entries that were used longest ago are dropped to make
  * room.
  *
  * The cache is not thread-safe: it belongs to one thread, or its user synchronizes access.
  *
  * @param budget  the most the kept entries may cost together
  * @param cost    what an entry costs; one each by default, so the budget is a number of entries
  * @param evicted told about every entry that was dropped to make room
  */
final class Lru[K, V](budget: Long, cost: V => Long = (_: V) => 1L, evicted: (K, V) => Unit = (_: K, _: V) => ()):
  // The JDK's linked map is the one structure that orders its entries by last access.
  private val entries = new LinkedHashMap[K, V](16, 0.75f, true)
  // The cost of the entries kept; put and eviction keep it in step with the map.
  private var total   = 0L

  def size: Int = entries.size

  /** The value for `key`, if kept. Counts as a use. */
  def get(key: K): Option[V] = Option(entries.get(key))

  /** Whether there is a value for `key`. Counts as no use. */
  def contains(key: K): Boolean = entries.containsKey(key)

  /** Drops the value for `key` and returns it, if kept. */
  def remove(key: K): Option[V] =
    val gone = Option(entries.remove(key))
    gone.foreach(value => total -= cost(value))
    gone

  /** Keeps `value` for `key`, replacing what was there, and evicts entries until the total is
    * within the budget. The new entry itself stays even if it alone exceeds the budget.
    */
  def put(key: K, value: V): Unit =
    Option(entries.put(key, value)).foreach(old => total -= cost(old))
    total += cost(value)
    while total > budget && entries.size > 1 do removeEldest().foreach(evicted(_, _))

  /** Drops and returns the entry that was used longest ago. */
  def removeEldest(): Option[(K, V)] =
    val eldest = entries.entrySet.iterator
    Option.when(eldest.hasNext) {
      val entry = eldest.next()
      total -= cost(entry.getValue)
      eldest.remove()
      (entry.getKey, entry.getValue)
    }

  /** Drops the entries owned by a caller that has finished with them. */
  def removeWhere(matches: K => Boolean): Unit =
    entries.entrySet().removeIf { entry =>
      val drop = matches(entry.getKey)
      if drop then total -= cost(entry.getValue)
      drop
    }: Unit

  /** The value for `key`, made and kept if it is not there. */
  def getOrElseUpdate(key: K)(make: => V): V =
    get(key).getOrElse {
      val value = make
      put(key, value)
      value
    }
