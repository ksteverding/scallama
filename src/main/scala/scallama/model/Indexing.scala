package scallama.model

import scala.collection.mutable
import scallama.backend.{AxisPositions, Backend, BlockChoice, BlockPlaces, BlockTurn, Rotation, Span}

/** Attention that reads the blocks an indexer chooses (Qwen4), for a sequence that may grow
  * beyond what such attention reads whole: the layer's projections of its input to a raw key
  * and to queries of the indexer are in `keys` and `queries`, and `attend` stores, chooses and
  * attends for one stretch of rows. The sequence's raw and pooled keys are kept in a memory
  * of their own (`LayerMemory.index`), which a rewind need not restore: like the cache, it is
  * only read up to the sequence's end, and a block cut open gets its key anew when completed.
  *
  * @param axes the axis each rotary pair of a head of the model turns by, where it has several
  */
private[model] final class Indexing[B <: Backend & Singleton](val backend: B, shape: IndexerShape, maxBatch: Int, axes: Option[Array[Int]]):
  import backend.{Buf, Weight}
  private val choice  = BlockChoice(shape.heads, shape.headDim, shape.budget / shape.block, shape.block)
  val keys: Buf       = backend.alloc(maxBatch * shape.headDim)
  val queries: Buf    = backend.alloc(maxBatch * shape.heads * shape.headDim)
  private val chosen  = backend.alloc(maxBatch * choice.most)
  private val turns   = mutable.Map.empty[Int, BlockTurn]
  // One array for all passes: a card keeps a table for it.
  private val ownAxes = axes.fold(new Array[Int](shape.headDim / 2))(_.take(shape.headDim / 2))

  /** The places the indexer turns by, where a row of the stretch or the first row of a block
    * it completes is not at its place in the sequence on every axis.
    *
    * @param firsts time, row and column of the first row of each block the stretch completes
    */
  private def placed(span: Span, rows: Option[AxisPositions], firsts: Option[Array[Int]]): Option[BlockPlaces] =
    val from = span.pos0 / shape.block
    def atPlace(of: Array[Int])(i: Int) = of(i) == (from + i / 3) * shape.block
    val moved = firsts.filter(of => rows.isDefined || !of.indices.forall(atPlace(of)))
    moved.map { of =>
      val own = rows.fold(Array.tabulate(3 * span.n)(i => span.pos0 + i / 3))(_.at)
      BlockPlaces(AxisPositions(own, ownAxes), AxisPositions(of, ownAxes))
    }

  private def turn(slot: Int, rotation: Rotation) = turns.getOrElseUpdate(slot, {
    val rows = rotation.frequencies.take(shape.headDim / 2)
    BlockTurn(rows, rows.map(_ * shape.block), rotation.pairing)
  })

  /** Whether every row of the stretch reads every block before it, as no block is then left
    * out: attention that reads the whole sequence gives the same, and the indexer only keeps
    * the keys (`keep`).
    */
  def readsWhole(span: Span): Boolean = (span.pos0 + span.n) / shape.block <= choice.most

  /** Keeps the raw keys of the stretch and the keys of the blocks it completes, for the rows
    * that will choose among them, without choosing.
    */
  def keep(slot: Int, rotation: Rotation, keyGain: Weight, memory: backend.Memory, span: Span, eps: Float, firsts: Option[Array[Int]]): Unit =
    require(rotation.positions.isEmpty || firsts.isDefined, "rows that are not at their place in the sequence need the places of their blocks")
    backend.keepBlockKeys(keys, backend.Continued(memory, span), slot, choice, keyGain, eps, turn(slot, rotation), placed(span, rotation.positions, firsts))

  /** @param gains the gains of the layer's queries and keys, where it normalizes them, and of the indexer's keys and queries */
  def attend(l: Int, slot: Int, rotation: Rotation, gains: (Option[Weight], Option[Weight], Weight, Weight), cache: backend.KvCache, memory: backend.Memory,
      span: Span, heads: Int, kvHeads: Int, headDim: Int, valueGain: Option[Weight], eps: Float, scale: Float, q: Buf, k: Buf, v: Buf, out: Buf,
      firsts: Option[Array[Int]] = None): Unit =
    require(rotation.positions.isEmpty || firsts.isDefined, "rows that are not at their place in the sequence need the places of their blocks")
    backend.prepareQueries(q, span, heads, headDim, gains(0), eps, rotation)
    backend.storeKeysValues(cache, l, span, k, v, kvHeads, headDim, gains(1), valueGain, eps, rotation)
    backend.chooseBlocks(keys, queries, backend.Continued(memory, span), slot, choice, gains(2), gains(3), eps, turn(slot, rotation), chosen,
      placed(span, rotation.positions, firsts))
    backend.attendChosen(q, cache, l, span, heads, kvHeads, headDim, scale, chosen, choice, out)

private[model] object Indexing:
  /** Time, row and column of the first row of each block that a stretch completes, for a
    * model with an indexer and positions on several axes: `held` are the places of the rows
    * the sequence holds, `coming` those of the rows of the pass after them.
    */
  def firsts(config: ModelConfig, span: Span, held: collection.IndexedSeq[Place], coming: IndexedSeq[Place]): Option[Array[Int]] =
    config.indexer.filter(_ => config.ropeAxes.nonEmpty).map { ix =>
      (span.pos0 / ix.block until (span.pos0 + span.n) / ix.block).toArray.flatMap { b =>
        val row = b * ix.block
        (if row < held.length then held(row) else coming(row - held.length)).axes
      }
    }
