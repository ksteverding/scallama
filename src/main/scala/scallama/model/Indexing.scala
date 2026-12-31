package scallama.model

import scala.collection.mutable
import scallama.backend.{AxisPositions, Backend, BlockChoice, BlockPlaces, BlockRotation, MemorySize, Rotation, Span}

/** Attention that reads the blocks an indexer chooses (Qwen4), for a sequence that may grow
  * beyond what such attention reads whole. `keys` holds the layer's projection of its input
  * to a raw key, and `queries` holds its projection to the indexer's queries. `attend`
  * stores, chooses and attends for one segment of rows. The pooled keys in `LayerMemory.index`
  * are read only up to the last complete block. A rewind restores the open block with the
  * recurrent state. The engine thread reuses the projection and choice buffers for one
  * batch at a time.
  *
  * @param axes the axis each rotary pair of a head of the model rotates by, where it has
  *             several
  */
private[model] final class Indexing[B <: Backend & Singleton](val backend: B, shape: IndexerShape, maxBatch: Int, axes: Option[Array[Int]]):
  import backend.{Buf, Weight}
  val choice          = BlockChoice(shape.heads, shape.headDim, shape.budget / shape.block, shape.block)
  val keys: Buf       = backend.alloc(Math.multiplyExact(maxBatch, shape.headDim))
  val queries: Buf    = backend.alloc(Math.multiplyExact(maxBatch, Math.multiplyExact(shape.heads, shape.headDim)))
  val chosen          = backend.alloc(Math.multiplyExact(maxBatch, choice.most))
  // The card keeps a table for each array it gets. Each slot names one layer, so the
  // engine thread can reuse its two frequency arrays and the same axes across passes.
  private val turns   = mutable.Map.empty[Int, BlockRotation]
  private val ownAxes = axes.fold(new Array[Int](shape.headDim / 2))(_.take(shape.headDim / 2))

  /** The axis positions the indexer rotates by, where a row of the segment or the first row
    * of a block it completes is not at its position in the sequence on every axis.
    *
    * @param firsts time, row and column of the first row of each block the segment completes
    */
  private def placed(span: Span, rows: Option[AxisPositions], firsts: Option[Array[Int]]): Option[BlockPlaces] =
    val from = span.pos0 / shape.block
    def atPlace(of: Array[Int])(i: Int) = of(i) == (from + i / 3) * shape.block
    val moved = firsts.filter(of => rows.isDefined || !of.indices.forall(atPlace(of)))
    moved.map { of =>
      val own = rows.fold(Array.tabulate(3 * span.n)(i => span.pos0 + i / 3))(_.at)
      BlockPlaces(AxisPositions(own, ownAxes), AxisPositions(of, ownAxes))
    }

  private def turn(slot: Int, rotation: Rotation): BlockRotation = turns.getOrElseUpdate(slot, {
    val rows = rotation.frequencies.take(shape.headDim / 2)
    BlockRotation(rows, rows.map(_ * shape.block), rotation.pairing)
  })

  /** The pooled keys of a sequence with its open block, which is part of its recurrent state where it has one. */
  def held(index: backend.Memory, state: Option[backend.Memory]): backend.Memory = state.fold(index)(backend.blockIndex(index, _))

  /** Whether every row of the segment reads every block before it. No block is then left out.
    * Attention that reads the whole sequence gives the same, and the indexer only keeps the
    * keys (`keep`).
    */
  def readsWhole(span: Span): Boolean = (span.pos0 + span.n) / shape.block <= choice.most

  /** Keeps the open block and the keys of the blocks that this segment completes, for the rows
    * that will choose among them. It does not choose itself.
    */
  def keep(slot: Int, rotation: Rotation, keyGain: Weight, memory: backend.Memory, span: Span, eps: Float, firsts: Option[Array[Int]]): Unit =
    require(rotation.positions.isEmpty || firsts.isDefined, "rows that are not at their place in the sequence need the places of their blocks")
    backend.keepBlockKeys(keys, backend.Continued(memory, span), slot, choice, keyGain, eps, turn(slot, rotation), placed(span, rotation.positions, firsts))

  def attend(l: Int, slot: Int, rotation: Rotation, gains: Indexing.Gains[Weight])(
      cache: backend.KvCache, memory: backend.Memory, span: Span)(
      heads: Int, kvHeads: Int, headDim: Int, valueGain: Option[Weight], eps: Float, scale: Float)(
      q: Buf, k: Buf, v: Buf, out: Buf, firsts: Option[Array[Int]] = None): Unit =
    require(rotation.positions.isEmpty || firsts.isDefined, "rows that are not at their place in the sequence need the places of their blocks")
    backend.prepareQueries(q, span, heads, headDim, gains.query, eps, rotation)
    backend.storeKeysValues(cache, l, span, k, v, kvHeads, headDim, gains.key, valueGain, eps, rotation)
    backend.chooseBlocks(keys, queries, backend.Continued(memory, span), slot, choice, gains.indexKey, gains.indexQuery, eps, turn(slot, rotation), chosen,
      placed(span, rotation.positions, firsts))
    backend.attendChosen(q, cache, l, span, heads, kvHeads, headDim, scale, chosen, choice, out)

private[model] object Indexing:
  /** The scales of the layer's queries and keys, where it normalizes them, and of the indexer's keys and queries. */
  final case class Gains[W](query: Option[W], key: Option[W], indexKey: W, indexQuery: W)

  /** Tests bind this while loading a model to compare against the full raw index in the same build. */
  val fullIndex: ScopedValue[Boolean] = ScopedValue.newInstance()

  /** The open block follows the n-gram rows in the history plane. This puts the raw keys at a
    * mark under the same ownership as the rest of the state. That includes a mark inside a
    * check.
    */
  def state(config: ModelConfig, context: Int): Option[MemorySize] = config.memory.map { size =>
    config.indexer.filter(ix => !config.keepsRawKeys && context > ix.exactUntil).fold(size) { ix =>
      val keys = Math.multiplyExact(config.recurrent.count(!_), ix.block - 1)
      size.copy(history = Math.addExact(size.history, Math.multiplyExact(keys, ix.headDim)))
    }
  }

  /** Time, row and column of the first row of each block that a segment completes, for a
    * model with an indexer and positions on several axes. `held` gives the positions of the
    * rows the sequence holds, and `coming` those of the rows of the pass after them.
    */
  def firsts(config: ModelConfig, span: Span, held: collection.IndexedSeq[InputPosition], coming: IndexedSeq[InputPosition]): Option[Array[Int]] =
    config.indexer.filter(_ => config.ropeAxes.nonEmpty).map { ix =>
      (span.pos0 / ix.block until (span.pos0 + span.n) / ix.block).toArray.flatMap { b =>
        val row = b * ix.block
        (if row < held.length then held(row) else coming(row - held.length)).axes
      }
    }
