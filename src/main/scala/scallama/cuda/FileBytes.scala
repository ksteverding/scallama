package scallama.cuda

/** Bytes as the files of a model hold them. The same weights can take more on the card, where some
  * types are expanded, so the one is not taken for the other. (In a file of its own: beside its
  * users an opaque type would be a plain number to them.)
  */
private[cuda] opaque type FileBytes = Long

private[cuda] object FileBytes:
  def apply(bytes: Long): FileBytes = bytes

  extension (bytes: FileBytes) def count: Long = bytes
