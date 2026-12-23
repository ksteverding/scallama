package scallama.backend

/** What a sequence had on the device and has in host memory now, its device memory given back.
  * `back` makes it on the device again at a size of `S`, which may be another than it had, and
  * then the host memory is given back; where that fails the copy stays. Where the device memory could
  * not be given back after the copy was made, `KvLost` is thrown: it is not to be used again.
  */
private[scallama] trait Stowed[S, A] extends AutoCloseable:
  def back(size: S): A
  /** Host memory it takes. */
  def bytes: Long

/** What experts would do with some device memory: the nanoseconds they would save each row of a
  * pass, and how many a byte takes on its way to the device or back.
  */
private[scallama] final case class LendingWorth(savedPerRow: Double, perByte: Double)
