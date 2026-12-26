package scallama.cuda

/** A descriptor shared by the layers of a pass. Each instance owns its scratch so
  * dense and paged launches can alternate without invalidating each other's tables.
  */
private final class DeviceRows[A](driver: DeviceBlocks, storage: DeviceMemory#Scratch, wordsPerRow: Int):
  private final class Uploaded(val rows: Seq[A], val block: DeviceMemory.Allocation)
  private var uploaded = Option.empty[Uploaded]

  def apply(rows: Seq[A])(words: A => Iterator[Long]): DevPtr = all(rows, 1)(_.iterator.flatMap(words))

  /** A table with `each` rows of words for every one of `rows`, which `words` makes of them all: uploaded where the
    * rows are not those of the call before.
    */
  def all(rows: Seq[A], each: Int)(words: Seq[A] => Iterator[Long]): DevPtr =
    val block = storage.allocation(CacheStorage.bucket(rows.size.toLong * each) * wordsPerRow * 8L)
    if !uploaded.exists(previous => (block eq previous.block) && previous.rows == rows) then
      uploaded = None
      driver.upload(block.ptr, words(rows).toArray)
      uploaded = Some(Uploaded(rows, block))
    block.ptr
