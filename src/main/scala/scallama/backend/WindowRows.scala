package scallama.backend

/** What the layers with a window of a cache hold of the positions before a mark, kept in host
  * memory. They are all the rows that positions from the mark onwards read there. A sequence
  * that has gone round a ring has overwritten them. So a sequence that goes back to the mark,
  * or begins there with what another sequence read (`model.Fork`), gets them from here
  * (`model.LayerMemory`).
  */
private[scallama] trait WindowRows[C] extends AutoCloseable:
  /** Host memory they take. */
  def bytes: Long

  /** Writes them where `cache` keeps those positions. The cache must be of the same model and
    * have room for the mark. It may be of any size.
    */
  def into(cache: C): Unit
