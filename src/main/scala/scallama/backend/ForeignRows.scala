package scallama.backend

import java.lang.foreign.MemorySegment

/** The keys and values of one layer that another backend's cache holds, for attention on
  * this backend (`Backend.overRows`). A split's streamed layer projects on the GPU while its
  * cache stays with the CPU, which decodes from it; the GPU attends to a copy.
  *
  * @param of        what the rows belong to. A backend's taken rows stay valid while it
  *                  receives an equal value for this field and the rows that follow them
  * @param width     the number of values in a row of keys and in a row of values
  * @param positions the largest number of rows the cache will hold
  * @param packed    whether a row is stored as 8-bit blocks like a Q8 cache
  *                  (`KvCacheType.q8RowBytes`), and float32 otherwise
  * @param copy      writes rows starting at a first row, row after row as they are stored,
  *                  into memory that any thread may write to
  */
final case class ForeignRows(of: ForeignRows.Of, width: Int, positions: Int, packed: Boolean, copy: ForeignRows.Copy):
  /** Bytes of a row as `copy` writes it. */
  def rowBytes: Long = if packed then KvCacheType.q8RowBytes(width) else width * 4L

object ForeignRows:
  /** One pass of one layer over one sequence. `pass` and `sequence` are compared by object
    * identity, so a later pass over the same rows is a different one.
    */
  final case class Of(pass: AnyRef, layer: Int, sequence: AnyRef)

  /** Copies rows `first` until `first + count` of the keys and of the values, `rowBytes` each. */
  trait Copy:
    def apply(first: Int, count: Int, keys: MemorySegment, values: MemorySegment): Unit

/** Attention whose keys and values another backend's cache holds. */
private[scallama] trait OverRows[B, W]:
  /** Whether attention here can handle heads of `shape`, with scores capped at `cap`, over
    * rows stored as 8-bit blocks (`packed`) or as float32.
    */
  def supports(shape: Heads, cap: Option[Float], packed: Boolean): Boolean

  /** Each query of `span` in `q`, already made ready, attends to `rows` up to its own
    * position and no further back than the window of `shape`. It writes its result into `out`.
    * The span is causal, and its rows are the last rows of `rows`. Where the heads have a
    * window, rows before the window of the span's first row may be gone from a ring; they are
    * not requested.
    */
  def attend(q: B, rows: ForeignRows, span: Span, shape: Heads, scale: Float, out: B, sinks: Option[W]): Unit
