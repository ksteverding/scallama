package scallama.backend

/** What a cache's layers with a window hold of the positions before a place, kept in host memory: all that the
  * positions from the place on read there. A sequence that has gone round a ring has written over them, so one that
  * goes back to the place, or begins there with what another read (`model.Fork`), has them from here
  * (`model.LayerMemory`).
  */
private[scallama] trait WindowRows[C] extends AutoCloseable:
  /** Host memory they take. */
  def bytes: Long

  /** Writes them where `cache` keeps those positions: a cache of the same model with room for the place, of any size. */
  def into(cache: C): Unit
