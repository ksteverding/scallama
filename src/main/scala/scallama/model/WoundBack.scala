package scallama.model

/** The position that a cache or a recurrent memory was really wound back to. Only they make one (`WoundBack.to`). A
  * sequence that took a number of its own for it would read on behind rows that the cache still counts.
  */
private[model] opaque type WoundBack = Int

private[model] object WoundBack:
  def to(position: Int): WoundBack = position
  extension (at: WoundBack) def position: Int = at
