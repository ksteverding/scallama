package scallama.backend

/** Copies whole pages of a sequence's keys and values between its cache and host memory, as
  * they are stored (docs/design.md, "Parked conversations"). A page holds `KvPages.BlockSize`
  * positions of every layer. Page `page` holds the positions from `page * KvPages.BlockSize`
  * onwards. What comes back is the same to the bit as what went out. It can go into any cache
  * with the same widths and format, whether its pages are shared or not. This works only for a
  * cache in which every layer holds every position in order: no ring, nothing cut out, no pool.
  *
  * `C` is the backend's cache.
  */
trait KvParking[C]:
  /** Host memory that holds one page. */
  type Page

  /** Bytes of host memory that one page takes. */
  def pageBytes: Long

  /** The most host memory that all pages together may take. It is either what the engine chose
    * from the host memory available when the model was loaded, or what it was told.
    */
  def budget: Long

  /** Memory for a page, or None if the host cannot spare the memory now. */
  def allocate(): Option[Page]

  def free(page: Page): Unit

  /** How many bytes the host is short of the memory it must keep free; 0 if it has enough. */
  def short: Long

  /** Copies page `page` of `cache` to `to`, memory from `allocate`. */
  def out(cache: C, page: Int, to: Page): Unit

  /** Copies `from` back into `cache` as page `page`, as `out` wrote it. The cache has privately
    * reserved the positions of that page for writing, and nothing else in the cache changes.
    */
  def in(cache: C, page: Int, from: Page): Unit
