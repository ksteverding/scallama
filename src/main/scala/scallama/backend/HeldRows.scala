package scallama.backend

import java.lang.foreign.MemorySegment

/** The keys and values of one layer that another backend's cache holds, for attention on
  * this one (`Backend.overRows`). A split's streamed layer projects on the card while its
  * cache stays with the processor, which decodes from it; the card attends to a copy.
  *
  * @param of        what the rows are of. Rows a backend has taken stay good while it is
  *                  given an equal value and the rows that follow them
  * @param width     values in a row of keys, and in a row of values
  * @param positions the most rows the cache will hold
  * @param packed    whether a row is 8-bit blocks as a Q8 cache stores them
  *                  (`KvCacheType.q8RowBytes`), float32 where not
  * @param copy      writes rows from a first one on, row after row as they are stored, into
  *                  memory any thread may write to
  */
final case class HeldRows(of: HeldRows.Of, width: Int, positions: Int, packed: Boolean, copy: HeldRows.Copy):
  /** Bytes of a row as `copy` writes it. */
  def rowBytes: Long = if packed then KvCacheType.q8RowBytes(width) else width * 4L

object HeldRows:
  /** One walk of one layer over one sequence: `pass` and `sequence` are told apart as
    * objects, so a later pass over the same rows is another walk.
    */
  final case class Of(pass: AnyRef, layer: Int, sequence: AnyRef)

  /** Rows `first` until `first + count` of the keys and of the values, `rowBytes` each. */
  trait Copy:
    def apply(first: Int, count: Int, keys: MemorySegment, values: MemorySegment): Unit

/** Attention whose keys and values another backend's cache holds. */
private[scallama] trait OverRows[B, W]:
  /** Whether heads of `shape`, their scores capped at `cap`, can attend so here to rows
    * stored as 8-bit blocks (`packed`) or as float32.
    */
  def supports(shape: Heads, cap: Option[Float], packed: Boolean): Boolean

  /** The queries of `span` in `q`, made ready, each attend to `rows` up to its own position,
    * and no further back than the window of `shape`, into `out`. The span is causal and its
    * rows are the last of `rows`. Where the heads have a window, rows before the window of the
    * span's first row may be gone from a ring: they are not asked for.
    */
  def attend(q: B, rows: HeldRows, span: Span, shape: Heads, scale: Float, out: B, sinks: Option[W]): Unit
