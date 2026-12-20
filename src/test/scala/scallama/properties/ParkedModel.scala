package scallama.properties

/** A plain model of `ParkedStore` as its documentation describes it, over any kind of key: the
  * resident keys least recently used first, the keys written under the fixed schedule, the
  * memory that made room and is spare, and the host's ledger (`live` pages, and how many
  * allocations it will still refuse). `most` is the pages the budget holds.
  */
final case class ParkedModel[K](most: Int, lru: Vector[K], fixed: Set[K], spare: Int, refusing: Int, live: Int):
  def resident(k: K): Boolean = lru.contains(k)
  private def touch(k: K): ParkedModel[K] = if resident(k) then copy(lru = lru.filterNot(_ == k) :+ k) else this

  /** What `ParkedStore.used` does: each key of the chain is used, from the last to the first. */
  def used(chain: Seq[K]): ParkedModel[K] = chain.reverseIterator.foldLeft(this)(_.touch(_))

  /** The pages of `keys` kept from its first, counting what `leading` uses: every key it looks up
    * (up to and including the first it does not take) and then the ones taken, last to first.
    */
  def leading(keys: Seq[K], fixedOnly: Boolean = false): (ParkedModel[K], Int) =
    def takes(k: K) = resident(k) && (!fixedOnly || fixed(k))
    val scanned = keys.indexWhere(k => !takes(k)) match
      case -1 => keys
      case i  => keys.take(i + 1)
    val found = keys.takeWhile(takes)
    (scanned.foldLeft(this)(_.touch(_)).used(found), found.length)

  def fixedLeading(keys: Seq[K]): Int = keys.takeWhile(fixed).length

  /** `park`: the model after it, the pages written (by number), and either that a write failed or how many pages are kept from the first. */
  def park(keys: IndexedSeq[K], fixedPages: Int, besides: IndexedSeq[K], failAt: Option[Int]): (ParkedModel[K], Vector[Int], Either[Unit, Int]) =
    val chain = keys.take(Math.min(most, Int.MaxValue))
    val (r1, protectedPages) = leading(besides)
    val shared = chain.iterator.zip(besides.iterator.take(protectedPages)).takeWhile(_ == _).length
    val (r2, there) = r1.leading(chain)
    @scala.annotation.tailrec
    def loop(r: ParkedModel[K], page: Int, writes: Vector[Int]): (ParkedModel[K], Vector[Int], Either[Unit, Int]) =
      def finish = (r.used(chain.take(there + writes.length)), writes, Right(there + writes.length))
      if page >= chain.length then finish
      else
        val kept = page + (protectedPages - shared)
        // Memory for the page: what a page that made room left, what the host gives within the budget
        // (it may refuse, and the refusal is used up), then the page used longest ago of the others.
        val (afterAsking, room) =
          if r.spare > 0 then (r, Some(r.copy(spare = r.spare - 1)))
          else
            val asked =
              if r.lru.size < most then (if r.refusing > 0 then (r.copy(refusing = r.refusing - 1), false) else (r.copy(live = r.live + 1), true))
              else (r, false)
            if asked._2 then (asked._1, Some(asked._1))
            else (asked._1, Option.when(asked._1.lru.size > kept)(asked._1.copy(lru = asked._1.lru.tail, fixed = asked._1.fixed - asked._1.lru.head)))
        room match
          case None => (afterAsking.used(chain.take(there + writes.length)), writes, Right(there + writes.length))
          case Some(next) =>
            if failAt.contains(writes.length) then (next.copy(spare = next.spare + 1).used(chain.take(page)), writes, Left(()))
            else
              val put = next.copy(lru = next.lru :+ chain(page), fixed = if page < fixedPages then next.fixed + chain(page) else next.fixed - chain(page))
              loop(put, page + 1, writes :+ page)
    loop(r2, there, Vector.empty)

  /** `giveBack`: the model after it and the bytes given back. */
  def giveBack(bytes: Long, pageBytes: Long): (ParkedModel[K], Long) =
    val count = Math.min(Math.ceilDiv(Math.max(bytes, 0L), pageBytes), (lru.size + spare).toLong).toInt
    val next = (0 until count).foldLeft(this) { (m, _) =>
      if m.spare > 0 then m.copy(spare = m.spare - 1, live = m.live - 1)
      else m.copy(lru = m.lru.tail, fixed = m.fixed - m.lru.head, live = m.live - 1)
    }
    (next, count * pageBytes)
