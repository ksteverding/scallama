package scallama.model

import scallama.backend.{KvPages, KvParking}

/** The pages of `model`'s sequences that go out of their caches into host memory and come
  * back (docs/design.md, "Parked conversations"), by `via`: what of a sequence is its own
  * beside the keys and values, and has to be right once pages were copied in.
  */
private[scallama] final class ParkedRows[M <: Transformer & Singleton](val model: M)(val via: KvParking[model.backend.KvCache]):
  import KvPages.BlockSize

  /** Whether whole pages of `session`'s keys and values can be parked and brought back as
    * they lie: every layer holds every position of a text in order, and making room for a
    * restore cannot cut or pool existing rows.
    */
  def parks(session: model.Session): Boolean = model.config.allowsSharedKv && !session.goesOn && session.cutAway == 0 && session.pool.isEmpty

  /** Brings the cache of `session` back to the device where its rows wait beside it. */
  def bringCache(session: model.Session): Unit = session.cache: Unit

  /** Copies page `page` of `session`, positions it has, out of its cache into `to`. */
  def out(session: model.Session, page: Int, to: via.Page): Unit =
    require(parks(session) && page >= 0 && (page + 1) * BlockSize <= session.position, s"page $page of a sequence of ${session.position} positions that parks")
    via.out(session.cache, page, to)

  /** Brings parked pages back behind the positions `session` has, a whole number of pages
    * that `prompt` begins with: `pages()` are the parked pages `prompt` begins with, from its
    * first, each of tokens only, and those behind what the sequence has are copied into its
    * cache and become its positions. They are asked for again once the cache has the memory,
    * since making room on the device can park another sequence and take pages for it. The
    * first `fixed` positions of `prompt` were written under the fixed schedule of passes.
    * This is checked after the copy and extends a sequence whose own prefix was fixed. Returns the position the sequence
    * has now; where a copy fails it has what it had.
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
      // Text is at its position on every axis (`Place.text`), where a model has several.
      if model.config.ropeAxes.nonEmpty then session.places ++= (from until until).map(Place.text)
      session.history.append(prompt.slice(from, until))
      if session.paged then model.backend.truncateKv(session.cache, until)
      if whole then session.certifyPrefix(Math.max(from, Math.min(fixed, until)))
    session.position
