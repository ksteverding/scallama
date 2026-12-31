package scallama.model

import scallama.backend.{Backend, KvLayout}

/** Rotates the keys of the first `rows` rows of a sequence by `by` positions, so that they come
  * right before what is left when rows behind them were taken out (`Layers.rotateFirst`). The
  * cache is laid out as `layout` says and holds `used` rows.
  */
private[model] trait TurnFirst[Cache]:
  def apply(cache: Cache, layout: KvLayout, rows: Int, by: Int, used: Int): Unit

  /** Takes `drop` rows out behind the first `rows` ones. A pair of devices takes them out of both caches. */
  def cut(device: Backend)(cache: device.KvCache, rows: Int, drop: Int, used: Int): Unit = device.cutKv(cache, rows, drop, used)

  /** Whether the sequence may also go on with a pool of pages. A pair of devices has none. */
  def supportsPool: Boolean = true
