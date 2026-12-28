package scallama

import scallama.backend.KvPages

/** A session can resume on any boundary reached by this schedule from position zero. The first
  * products have room for the pieces of two sequences, a page of rows each. Later absolute boundaries double up to the
  * model batch size. A long full block then fills a product without padding. Only the final,
  * uncertified tail can select a smaller physical product.
  */
private[scallama] final class PromptBlocks(maxBatch: Int):
  private val limit = Integer.highestOneBit(maxBatch)
  private val page = limit.min(KvPages.BlockSize)

  def block(position: Int): Int = Integer.highestOneBit(position.max(page)).min(limit)
  def boundary(common: Int): Int = common / block(common) * block(common)

  def rows(position: Int, take: Int): Int =
    if position < 2 * page then maxBatch.min(2 * page)
    else page.max(2 * Integer.highestOneBit(take - 1))

  final case class Chunk[A](job: A, take: Int, rows: Int)

  /** Adjacent prompt segments with the same physical width can share a product up to that width. */
  def packs[A](jobs: Vector[A])(shape: A => (Int, Int)): Iterator[Vector[Chunk[A]]] =
    val shaped = jobs.map { a =>
      val (position, pending) = shape(a)
      val take = block(position).min(pending)
      Chunk(a, take, rows(position, take))
    }
    Iterator.unfold(shaped) { left =>
      left.headOption.map { first =>
        val same = left.iterator.takeWhile(_.rows == first.rows)
        val fits = same.map(_.take).scanLeft(0)(_ + _).drop(1).takeWhile(_ <= first.rows).size
        left.splitAt(fits)
      }
    }
