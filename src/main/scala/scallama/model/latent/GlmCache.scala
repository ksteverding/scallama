package scallama.model.latent

import scallama.Sizes
import scallama.backend.{KvPages, RopePairing, ApplyRotation}
import scallama.loop
import java.util.Arrays

/** One sequence of compressed rows. A page stores all layers, then rows within each layer.
  * Each row holds the latent vector used for both keys and values, followed by the rotated key.
  */
private[model] final class GlmCache(val config: GlmConfig, val capacity: Int):
  import GlmCache.Cursor
  import KvPages.BlockSize

  require(capacity >= 0 && capacity <= config.context, "invalid GLM cache capacity")
  private val width = config.rowWidth
  private val pageSize = Math.multiplyExact(Math.multiplyExact(config.layers, BlockSize), width)
  private val table = KvPages[Array[Float]](capacity, () => new Array[Float](pageSize), _ => (),
    (from, to) => System.arraycopy(from, 0, to, 0, pageSize))

  // One thread owns the sequence. All layers append at the same row until it commits the pass.
  private var cursor = Cursor(0)

  def length: Int = cursor.length
  def position: Int = cursor.dropped + length

  /** Roll back an unsuccessful append, including the earlier chunks of a long prompt. */
  private[latent] def checkpoint(): () => Unit =
    val before = cursor
    () =>
      table.truncate(before.length)
      cursor = before

  private[latent] def prepare(n: Int): Unit =
    require(cursor.pending == 0 && n > 0 && n <= capacity - length && n <= Int.MaxValue - position,
      "invalid GLM cache append")
    table.prepare(length, length + n)
    cursor = cursor.copy(pending = n)

  private[latent] def commit(n: Int): Unit =
    require(n > 0 && n == cursor.pending, "commit must cover the prepared GLM rows")
    cursor = Cursor(length + n, cursor.dropped)

  /** Attention can read rows of the current pass as soon as this layer has stored them. */
  private[latent] def page(row: Int): Array[Float] =
    require(row >= 0 && row < length + cursor.pending, "row outside the prepared GLM cache")
    table(row / BlockSize)

  private[latent] def offset(layer: Int, row: Int): Int =
    require(layer >= 0 && layer < config.layers, "invalid GLM cache layer")
    (layer * BlockSize + row % BlockSize) * width

  private[latent] def store(layer: Int, row: Int, src: Array[Float], at: Int): Unit =
    require(row >= length && row < length + cursor.pending, "GLM stores must append prepared rows")
    table.requireWritable(row, row + 1)
    System.arraycopy(src, at, page(row), offset(layer, row), width)

  def snapshot(layer: Int, row: Int): Array[Float] =
    val start = offset(layer, row)
    Arrays.copyOfRange(page(row), start, start + width)

  def shareFrom(source: GlmCache, rows: Int): Unit =
    require(config eq source.config, "GLM caches must belong to the same model")
    require(cursor.pending == 0 && source.cursor.pending == 0 && source.position == source.length && rows <= source.length,
      "only an uncut, committed prefix can be shared")
    table.shareFrom(source.table, rows)
    cursor = Cursor(rows)

  def truncate(rows: Int): Unit =
    require(cursor.pending == 0 && rows >= 0 && rows <= length, "invalid GLM cache truncation")
    table.truncate(rows)
    cursor = Cursor(rows, if rows == 0 then 0 else cursor.dropped)

  /** Move the suffix to the left without changing its absolute positions. Rotate the prefix
    * forward by the same distance so it still immediately precedes the suffix.
    */
  def cut(keep: Int, drop: Int): Unit =
    require(cursor.pending == 0 && keep >= 0 && drop > 0 && keep <= length - drop, "invalid GLM cache cut")
    val remaining = length - drop
    val tails = new Array[Float](Sizes.elements(keep.min(BlockSize), config.rotary))
    val frequencies = config.frequencies
    // Both the rotation and the move write rows. Copy any shared destination pages first.
    table.prepare(0, remaining)
    loop(config.layers) { layer =>
      loop(0, keep, BlockSize) { first =>
        val rows = (keep - first).min(BlockSize)
        val block = page(first)
        val start = offset(layer, first) + config.rank
        val dim = config.rotary
        loop(rows)(i => System.arraycopy(block, start + i * width, tails, i * dim, dim))
        ApplyRotation(tails, rows, 1, dim, frequencies, RopePairing.Adjacent, drop)
        loop(rows)(i => System.arraycopy(tails, i * dim, block, start + i * width, dim))
      }
      loop(keep, remaining, 1) { row =>
        val from = row + drop
        System.arraycopy(page(from), offset(layer, from), page(row), offset(layer, row), width)
      }
    }
    table.truncate(remaining)
    cursor = Cursor(remaining, cursor.dropped + drop)

private[model] object GlmCache:
  private final case class Cursor(length: Int, dropped: Int = 0, pending: Int = 0)

  def bytes(caches: Seq[GlmCache]): Long =
    KvPages.unique(caches.map(_.table)).iterator.map(_.length * 4L).sum
