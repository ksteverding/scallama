package scallama.model

import scallama.backend.{CpuBackend, CpuKvParking, HeapMemory, KvPages, KvParking, MemoryFault}

/** The pages of `model`'s sequences that go out of their caches into host memory and come
  * back (docs/design.md, "Parked conversations"), copied by `via`. The class also handles
  * the parts of a sequence that are its own beside the keys and values; they have to be
  * right once pages are copied in.
  */
private[scallama] sealed abstract class ParkedRows[M <: Transformer & Singleton]:
  val model: M
  type Cache
  val via: KvParking[Cache]
  protected def cache(session: model.Session): Cache

  import KvPages.BlockSize

  /** Whether whole pages of `session`'s keys and values can be parked and brought back as
    * they are. This needs every layer to hold every position of a text in order, and making
    * room for a restore must not cut or pool existing rows.
    */
  def parks(session: model.Session): Boolean = model.config.allowsSharedKv && !session.slides && session.cutAway == 0 && session.pool.isEmpty

  /** Brings the cache of `session` back to the device if its rows wait in host memory. */
  def bringCache(session: model.Session): Unit = session.cache: Unit

  /** Copies page `page` of `session` out of its cache into `to`. The session must have
    * every position of the page.
    */
  def out(session: model.Session, page: Int, to: via.Page): Unit =
    require(parks(session) && page >= 0 && (page + 1L) * BlockSize <= session.position, s"page $page of a sequence of ${session.position} positions that parks")
    via.out(cache(session), page, to)

  protected def reserve(session: model.Session, rows: Int): Boolean =
    if !session.room(rows) then false
    else
      session.reserveAppend(rows)
      true

  /** Brings parked pages back after the positions `session` has. Those positions must fill
    * whole pages, and `prompt` must begin with them. `pages()` returns the parked pages that `prompt`
    * begins with, from its first page; each page holds tokens only. Pages after what the
    * sequence has are copied into its cache and become its positions. `pages()` is asked for
    * again once the cache has the memory, because making room on the device can park another
    * sequence and take pages for it. The first `fixed` positions of `prompt` were written
    * under the fixed schedule of passes. After the copy they extend the fixed prefix of
    * a sequence whose own positions were all written that way. The method returns
    * the position the sequence has now; where a copy fails, the sequence has what it had.
    */
  def back(session: model.Session, prompt: Array[Input], fixed: => Int)(pages: () => IndexedSeq[via.Page]): Int =
    val (from, first) = (session.position, session.position / BlockSize)
    require(parks(session) && from % BlockSize == 0 && session.commonPrefix(prompt) == from, "parked pages follow whole pages of the same text")
    val reserved = pages().length
    val more = (reserved - first) * BlockSize
    if more > 0 && reserve(session, more) then
      val back  = pages().take(reserved)
      val until = Math.max(back.length, first) * BlockSize
      for page <- first until back.length do via.in(cache(session), page, back(page))
      val whole = session.fixedPrefix == from
      // Where a model has several axes, text is at its position on every axis (`InputPosition.text`).
      if model.config.ropeAxes.nonEmpty then session.places ++= (from until until).map(InputPosition.text)
      session.history.append(prompt.slice(from, until))
      if session.paged then session.capacity.keepReserved(0)
      if whole then session.certifyPrefix(Math.max(from, Math.min(fixed, until)))
    session.position

private[scallama] object ParkedRows:
  def apply[M <: Transformer & Singleton](owner: M)(copy: KvParking[owner.backend.KvCache]): ParkedRows[M] =
    new ParkedRows[M]:
      val model: owner.type = owner
      type Cache = owner.backend.KvCache
      val via = copy
      protected def cache(session: model.Session): Cache = session.cache

  /** A parked page is published once, after both ranges have filled their layers.
    * A restore can therefore never find just one side of a prefix.
    */
  def paired[M <: Transformer & Singleton](owner: M)(copy: KvParking[owner.Session]): ParkedRows[M] =
    new ParkedRows[M]:
      val model: owner.type = owner
      type Cache = owner.Session
      val via = copy
      protected def cache(session: model.Session): Cache = session

      // Restoring is optional. If either allocation fails, keep the whole
      // pages the slot had and let the scheduler read the rest of the prompt.
      override protected def reserve(session: model.Session, rows: Int): Boolean =
        try super.reserve(session, rows)
        catch case heap: OutOfMemoryError if MemoryFault.canRecover(heap) =>
          session.capacity.keepReserved(0)
          false

  def copies[M <: Transformer & Singleton](model: M, budget: Option[Long]): Either[String, KvParking[model.Session]] =
    model.backend match
      case cpu: CpuBackend =>
        val pages = CpuKvParking(cpu, model.config.kvWidths.toIndexedSeq, budget.getOrElse(HeapMemory.live.headroom))
        if pages.pageBytes <= 0 || pages.pageBytes > pages.budget then Left("not enough memory for a page of both ranges")
        else Right(new KvParking[model.Session]:
          type Page = CpuBackend.Kv
          export pages.{allocate, free, short, pageBytes, budget}

          private def both(session: model.Session)(copy: CpuBackend.Kv => Unit): Unit =
            session.cache match
              case last: CpuBackend.Kv =>
                copy(session.host.get.cache)
                copy(last)
              case _ => throw IllegalArgumentException("expected two CPU caches")

          def out(session: model.Session, page: Int, to: Page): Unit = both(session)(pages.out(_, page, to))
          def in(session: model.Session, page: Int, from: Page): Unit = both(session)(pages.in(_, page, from)))
      case _ => Left("parking two layer ranges requires two CPU backends")
