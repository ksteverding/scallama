package scallama.backend

/** Whole pages of a sequence's keys and values copied out of its cache into host memory and
  * back, as they are stored (docs/design.md, "Parked conversations"): `KvPages.BlockSize`
  * positions of every layer a page, page `page` holding positions `page * KvPages.BlockSize`
  * onwards. What comes back is what went out, to the bit, into any cache of the same widths
  * and format, of shared pages or not. Only for a cache every layer of which holds every
  * position in order: no ring, nothing cut out, no pool.
  *
  * `C` is the backend's cache.
  */
trait KvParking[C]:
  /** Host memory that holds one page. */
  type Page

  /** Bytes of host memory one page takes. */
  def pageBytes: Long

  /** The most host memory the pages may take together: what the engine chose from the host's
    * memory as it was when the model had been loaded, or what it was told.
    */
  def budget: Long

  /** Memory for a page, or None where the host has not the memory to spare now. */
  def allocate(): Option[Page]

  def free(page: Page): Unit

  /** How many bytes the host is short of what it has to keep free; 0 where it has them. */
  def short: Long

  /** Copies page `page` of `cache` to `to`, memory from `allocate`. */
  def out(cache: C, page: Int, to: Page): Unit

  /** Copies `from`, written by `out`, into `cache` as its page `page`, whose positions the
    * cache has privately reserved for writing; nothing else of the cache changes.
    */
  def in(cache: C, page: Int, from: Page): Unit
