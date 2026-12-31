package scallama.model

import scala.collection.mutable
import scallama.loop

private[model] object TensorExchange:
  final case class Message(op: String, phase: Int, from: Int, to: Int, bytes: Int)

/** The thread coordinating one decode step copies the payload of each send and keeps its record. */
private[model] final class TensorExchange(size: Int, pairs: Boolean = false):
  import TensorExchange.Message
  require(size == 1 || size == 2 || size == 4)

  private val sent = mutable.ArrayBuffer.empty[Message]
  def messages: Vector[Message] = sent.toVector

  private def send(op: String, phase: Int, from: Int, to: Int, row: Array[Float]): Array[Float] =
    if row.nonEmpty then sent += Message(op, phase, from, to, Math.multiplyExact(row.length, java.lang.Float.BYTES)): Unit
    row.clone()

  /** In the second phase both ranks with the embedding send it to their other neighbor. */
  def broadcast(owner: Int, row: Array[Float]): Vector[Array[Float]] =
    require(owner >= 0 && owner < size)
    val rows = Array.fill(size)(Array.emptyFloatArray)
    rows(owner) = row.clone()
    val next = (owner + 1) % size
    if size > 1 then rows(next) = send("broadcast", 0, owner, next, rows(owner))
    if size == 4 then
      val previous = (owner + size - 1) % size
      val opposite = (next + 1) % size
      rows(previous) = send("broadcast", 1, owner, previous, rows(owner))
      rows(opposite) = send("broadcast", 1, next, opposite, rows(next))
    rows.toVector

  def sum(rows: Vector[Array[Float]]): Vector[Array[Float]] =
    require(rows.length == size && rows.forall(_.length == rows.head.length))
    if pairs && size > 1 then
      val first = paired(rows, 0)
      if size == 4 then paired(first, 1) else first
    else scatter(rows)

  /** Exchange complete rows on edges 01 and 23, then partial sums on 12 and 30. */
  private def paired(rows: Vector[Array[Float]], phase: Int): Vector[Array[Float]] =
    Vector.tabulate(size) { rank =>
      val direction = if (rank + phase) % 2 == 0 then 1 else -1
      val other = (rank + direction + size) % size
      val received = send("sum", phase, other, rank, rows(other))
      loop(received.length)(i => received(i) += rows(rank)(i))
      received
    }

  private def scatter(rows: Vector[Array[Float]]): Vector[Array[Float]] =
    val width = rows.head.length
    def start(i: Int): Int = i * (width / size) + i.min(width % size)
    val chunks = rows.map(row => Array.tabulate(size)(i => row.slice(start(i), start(i + 1))))
    ring(chunks, reduce = true)

  def gather(rows: Vector[Array[Float]]): Vector[Array[Float]] =
    require(rows.length == size)
    val chunks = Vector.tabulate(size) { rank =>
      Array.tabulate(size)(i => if i == rank then rows(rank) else Array.emptyFloatArray)
    }
    ring(chunks, reduce = false)

  /** At the first gather phase each rank holds its own complete chunk. Reduction starts
    * one rank past that owner. Each hop forwards the chunk received in the previous phase,
    * so a rank sends and receives different chunks even when we copy the sends in order.
    */
  private def ring(chunks: Vector[Array[Array[Float]]], reduce: Boolean): Vector[Array[Float]] =
    val op = if reduce then "sum" else "gather"
    val gatherAt = if reduce then size - 1 else 0
    for phase <- 0 until (gatherAt + size - 1); from <- chunks.indices do
      val to = (from + 1) % size
      val part = (from + size + gatherAt - phase) % size
      val received = send(op, phase, from, to, chunks(from)(part))
      if phase < gatherAt then loop(received.length)(i => received(i) += chunks(to)(part)(i))
      chunks(to)(part) = received
    chunks.map(_.flatten)
