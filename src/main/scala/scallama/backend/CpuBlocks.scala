package scallama.backend

import scallama.Sizes
import scallama.{loop, sumOf}
import java.util.Arrays

/** The CPU arithmetic for attention that reads chosen blocks (`Backend.chooseBlocks` and
  * `attendChosen`), written to be easy to read. The GPU kernels are checked against it.
  */
private[backend] object CpuBlocks:
  /** @param turn   rotates rows of `heads` vectors by the positions of a span: rows of the pass, or keys of blocks by their numbers
    */
  def keep(keys: Array[Float], memory: DeltaMemory, slot: Int, span: Span, choice: BlockChoice, keyGain: Array[Float], eps: Float,
      turn: (Array[Float], Span, Int, Boolean) => Unit): Unit = if span.n > 0 then
    import choice.{block, dim}
    val first = span.pos0
    val raw = memory.maps(slot)
    val open = first % block
    val (from, until) = (first / block, (first + span.n) / block)
    val start = if raw.nonEmpty then
      System.arraycopy(keys, span.row0 * dim, raw, first * dim, span.n * dim)
      from * block * dim
    else choice.offset(memory.history.length, memory.maps.length, slot)
    // Read the previous range's open block before replacing it with this range's last rows.
    def value(row: Int, i: Int) =
      if raw.nonEmpty then raw(start + row * dim + i)
      else if row < open then memory.history(start + row * dim + i)
      else keys((span.row0 + row - open) * dim + i)
    // The blocks this range completes get their key: the mean of their rows, normalized and
    // rotated to the first row's position.
    if until > from then
      val fresh = new Array[Float](Sizes.elements(until - from, dim))
      loop(until - from) { b =>
        val mean  = Array.tabulate(dim)(i => sumOf(block)(m => value(b * block + m, i).toDouble) / block)
        val scale = 1.0 / Math.sqrt(sumOf(dim)(i => mean(i) * mean(i)) / dim + eps)
        loop(dim)(i => fresh(b * dim + i) = (mean(i) * scale * keyGain(i)).toFloat)
      }
      turn(fresh, Span(0, until - from, from), 1, true)
      System.arraycopy(fresh, 0, memory.inputs(slot), from * dim, fresh.length)
    if raw.isEmpty then
      val left = (first + span.n) % block
      val rows = left.min(span.n)
      System.arraycopy(keys, (span.row0 + span.n - rows) * dim, memory.history, start + (left - rows) * dim, rows * dim)

  def choose(keys: Array[Float], queries: Array[Float], memory: DeltaMemory, slot: Int, span: Span, choice: BlockChoice,
      keyGain: Array[Float], queryGain: Array[Float], eps: Float, turn: (Array[Float], Span, Int, Boolean) => Unit, chosen: Array[Float]): Unit =
    import choice.{block, dim, heads, most}
    val first = span.pos0
    val pooled = memory.inputs(slot)
    keep(keys, memory, slot, span, choice, keyGain, eps, turn)
    loop(span.n * heads) { vector =>
      val at    = (span.row0 * heads + vector) * dim
      val scale = 1.0 / Math.sqrt(sumOf(dim)(i => queries(at + i).toDouble * queries(at + i)) / dim + eps)
      loop(dim)(i => queries(at + i) = (queries(at + i) * scale * queryGain(i)).toFloat)
    }
    turn(queries, span, heads, false)
    loop(span.n) { i =>
      val row     = span.row0 + i
      val visible = (first + i + 1) / block
      val best = if visible <= most then 0 until visible else
        val scores = Array.tabulate(visible) { b =>
          sumOf(heads)(h => Math.max(0.0, sumOf(dim)(d => queries((row * heads + h) * dim + d).toDouble * pooled(b * dim + d))))
        }
        // The best blocks; of equal ones the earlier.
        (0 until visible).sortBy(b => (-scores(b), b)).take(most).sorted
      loop(most)(k => chosen(row * most + k) = if k < best.length then best(k).toFloat else -1f)
    }

  /** A layer's keys or values, with `width` values per position: floats, or rows of the 8-bit cache. */
  enum Plane:
    case Floats(data: Array[Float], width: Int)
    case Bytes(data: Array[Byte], width: Int)

    /** The `n` values of position `cell`, starting at index `from`. */
    def head(cell: Int, from: Int, n: Int): Array[Float] = this match
      case Floats(data, width) => Arrays.copyOfRange(data, cell * width + from, cell * width + from + n)
      case Bytes(data, width) =>
        val got = new Array[Float](n)
        CpuQ8Kv.decodeHead(data, cell * Math.toIntExact(KvCacheType.q8RowBytes(width)), from, n, got, 0)
        got

  /** Each row of a key head reads the rows of its chosen blocks once for the query heads that share them. */
  def attend(q: Array[Float], keys: Plane, values: Plane, span: Span, heads: Int, kvHeads: Int, headDim: Int,
      scale: Float, chosen: Array[Float], choice: BlockChoice, out: Array[Float]): Unit =
    import choice.{block, most}
    val group = heads / kvHeads
    loop(span.n * kvHeads) { pair =>
      val (row, kvHead) = (span.row0 + pair / kvHeads, pair % kvHeads)
      val last          = span.pos0 + pair / kvHeads
      val visible       = (last + 1) / block
      val blocks        = Array.tabulate(Math.min(visible, most))(k => chosen(row * most + k).toInt)
      // The cells of the chosen blocks, then the row's own unfinished block up to the row.
      val cells  = blocks.flatMap(b => b * block until (b + 1) * block) ++ (visible * block to last)
      val kv     = kvHead * headDim
      val (k, v) = (cells.map(keys.head(_, kv, headDim)), cells.map(values.head(_, kv, headDim)))
      loop(group) { g =>
        val at      = (row * heads + kvHead * group + g) * headDim
        val scores  = k.map(key => sumOf(headDim)(d => q(at + d).toDouble * key(d)) * scale)
        val peak    = scores.max
        val weights = scores.map(s => Math.exp(s - peak))
        val total   = weights.sum
        loop(headDim)(d => out(at + d) = (sumOf(cells.length)(j => weights(j) * v(j)(d)) / total).toFloat)
      }
    }
