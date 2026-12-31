package scallama.cuda

import scallama.Sizes.aligned
import scallama.backend.{KvCacheType, KvPages}
import scallama.gguf.{GgmlType, Recode}
import scallama.model.{DeviceNeeds, LayerBudget}

private[scallama] object CudaLayerBudget:
  /** Take both memory figures before loading. Reserve library code, kernel
    * workspace and temporary copies in room.fixed on each card.
    */
  final case class Card(ordinal: Int, room: LayerBudget.Room, granule: Long, readable: GgmlType => Boolean = DeviceNeeds.nativeFormats):
    require(ordinal >= 0 && granule > 0 && WeightSlabs.Slab % granule == 0)

/** An estimate from tensor metadata and two memory readings. No driver or
  * compiled kernels are needed to compare cuts.
  */
private[scallama] final class CudaLayerBudget(request: LayerBudget, format: KvCacheType, exact: Boolean):
  import CudaLayerBudget.Card
  import request.{batch, config, context, file, sharing, slots}
  require(format != KvCacheType.Auto, "price one cache format at a time")
  require(!exact || format == KvCacheType.Native, "exact CUDA requires float32 KV")

  private val widths = config.kvWidths
  private def rowBytes(width: Int): Long =
    if format == KvCacheType.Q8 then KvCacheType.q8RowBytes(width)
    else width * (if exact then 4L else 2L)

  /** Each FP16 layer starts on a 16-byte boundary in CacheStorage. Private
    * keys and values are separate allocations. A page holds both planes.
    */
  private def cache(card: Card, range: Range): Long =
    val rows = if sharing then KvPages.BlockSize else context
    val plane = range.foldLeft(0L) { (sum, i) =>
      val bytes = Math.multiplyExact(rowBytes(widths(i)), rows.toLong)
      Math.addExact(sum, if !exact && format == KvCacheType.Native then DenseWorkspace.aligned(bytes) else bytes)
    }
    if sharing then
      val pages = KvSlabs(Math.multiplyExact(2L, plane), card.granule, card.room.free)
      val table = 8L * CacheStorage.bucket(Math.ceilDiv(context, KvPages.BlockSize))
      Math.addExact(pages.cache(context, slots), Math.multiplyExact(aligned(table, card.granule), slots.toLong))
    else Math.multiplyExact(2L * slots, aligned(plane, card.granule))

  private[cuda] def device(card: Card): LayerBudget.Device[Int] =
    lazy val weights = request.weights(t => Recode.storedType(t.tpe, card.readable).byteSize(t.elems))
    lazy val first = DenseBudget.activations(file, config, batch, card.granule, output = false)
    lazy val last = DenseBudget.activations(file, config, batch, card.granule)
    LayerBudget.Device(card.ordinal, card.room, range =>
      val buffers = if range.end == config.layers then last else first
      val stored = DenseBudget.allocated(weights(range), card.granule)
      Math.addExact(Math.addExact(stored, buffers), cache(card, range))
    )

  def choose(primary: Card, other: Card): Option[LayerBudget.Placement[Int]] =
    require(primary.ordinal != other.ordinal, "the layer ranges need different devices")
    LayerBudget.choose(config.layers, device(primary), device(other))
