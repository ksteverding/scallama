package scallama.model

import scallama.backend.{KvPages, KvParking}

/** The pages of `model`'s sequences that go out of their caches into host memory and come
  * back (docs/design.md, "Parked conversations"), copied by `via`. The class also handles
  * the parts of a sequence that are its own beside the keys and values; they have to be
  * right once pages are copied in.
  */
private[scallama] final class ParkedRows[M <: Transformer & Singleton](val model: M)(val via: KvParking[model.backend.KvCache]):
  import KvPages.BlockSize

  /** Whether whole pages of `session`'s keys and values can be parked and brought back as
    * they are. This needs every layer to hold every position of a text in order, and making
    * room for a restore must not cut or pool existing rows.
    */
  def parks(session: model.Session): Boolean = model.config.allowsSharedKv && !session.goesOn && session.cutAway == 0 && session.pool.isEmpty

  /** Brings the cache of `session` back to the device if its rows wait in host memory. */
  def bringCache(session: model.Session): Unit = session.cache: Unit

  /** Copies page `page` of `session` out of its cache into `to`. The session must have
    * every position of the page.
    */
  def out(session: model.Session, page: Int, to: via.Page): Unit =
    require(parks(session) && page >= 0 && (page + 1) * BlockSize <= session.position, s"page $page of a sequence of ${session.position} positions that parks")
    via.out(session.cache, page, to)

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
    if more > 0 && session.room(more) then
      session.reserveAppend(more)
      val back  = pages().take(reserved)
      val until = Math.max(back.length, first) * BlockSize
      for page <- first until back.length do via.in(session.cache, page, back(page))
      val whole = session.fixedPrefix == from
      // Where a model has several axes, text is at its position on every axis (`Place.text`).
      if model.config.ropeAxes.nonEmpty then session.places ++= (from until until).map(Place.text)
      session.history.append(prompt.slice(from, until))
      if session.paged then model.backend.truncateKv(session.cache, until)
      if whole then session.certifyPrefix(Math.max(from, Math.min(fixed, until)))
    session.position
