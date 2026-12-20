package scallama.cuda

/** A descriptor shared by the layers of a pass. Each instance owns its scratch so
  * dense and paged launches can alternate without invalidating each other's tables.
  */
private final class DeviceRows[A](driver: DeviceBlocks, storage: DeviceMemory#Scratch, wordsPerRow: Int):
  private final class Uploaded(val rows: Seq[A], val block: DeviceMemory.Allocation)
  private var uploaded = Option.empty[Uploaded]

  def apply(rows: Seq[A])(words: A => Iterator[Long]): DevPtr =
    val block = storage.allocation(CacheStorage.bucket(rows.size) * wordsPerRow * 8L)
    if !uploaded.exists(previous => (block eq previous.block) && previous.rows == rows) then
      uploaded = None
      driver.upload(block.ptr, rows.iterator.flatMap(words).toArray)
      uploaded = Some(Uploaded(rows, block))
    block.ptr
