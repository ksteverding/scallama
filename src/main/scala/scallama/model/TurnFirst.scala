package scallama.model

import scallama.backend.KvLayout

/** Rotates the keys of the first `rows` rows of a sequence by `by` positions, so that they come
  * right before what is left when rows behind them were taken out (`Layers.turnFirst`). The
  * cache is laid out as `layout` says and holds `used` rows.
  */
private[model] trait TurnFirst[Cache]:
  def apply(cache: Cache, layout: KvLayout, rows: Int, by: Int, used: Int): Unit
