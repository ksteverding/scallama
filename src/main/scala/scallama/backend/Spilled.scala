package scallama.backend

/** Something a sequence had on the device and now has in host memory, with its device memory
  * given back. `back` makes it on the device again at a size of `S`, which may differ from the
  * size it had, and then gives the host memory back. If that fails, the host copy stays. If
  * the device memory could not be given back after the copy was made, `KvLost` is thrown,
  * and the old object on the device must not be used again.
  */
private[scallama] trait Spilled[S, A] extends AutoCloseable:
  def back(size: S): A
  /** Host memory it takes. */
  def bytes: Long

/** What experts would do with some device memory: how many nanoseconds it would save for each
  * row of a pass, and how many nanoseconds one byte takes to copy to the device or back.
  */
private[scallama] final case class LendingBenefit(savedPerRow: Double, perByte: Double)
