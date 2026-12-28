package scallama

import java.security.MessageDigest
import scala.annotation.tailrec

/** A range of equal neighbouring items: their value, and the indices `from until until`. */
final case class Stretch[A](value: A, from: Int, until: Int):
  def length: Int = until - from
  /** This range in two parts that meet at `at`, or unchanged if `at` is not inside it. */
  def cutAt(at: Int): List[Stretch[A]] = if from < at && at < until then List(copy(until = at), copy(from = at)) else List(this)

extension [A](xs: IndexedSeq[A])
  /** The ranges of equal neighbouring items, in order. `Seq(a, a, b, a).runs` is
    * `List(Stretch(a, 0, 2), Stretch(b, 2, 3), Stretch(a, 3, 4))`.
    */
  def runs: List[Stretch[A]] =
    xs.indices.foldRight(List.empty[Stretch[A]]) { (i, later) =>
      later match
        case next :: rest if next.value == xs(i) => next.copy(from = i) :: rest
        case _                                   => Stretch(xs(i), i, i + 1) :: later
    }

extension [A](xs: Seq[A])
  /** The sequence with every item that `follows` the one before it joined into that one. A
    * chain of any length becomes one item. `follows` is asked of neighbouring items as they
    * were in the input. `join` receives what has been joined so far and the next item.
    */
  def chained(follows: (A, A) => Boolean)(join: (A, A) => A): Vector[A] =
    xs.zip(None +: xs.map(Some(_))).foldLeft(Vector.empty[A]) { case (done, (item, before)) =>
      if before.exists(follows(_, item)) then done.init :+ join(done.last, item) else done :+ item
    }

extension [A: Ordering](values: Iterable[A])
  /** The value in the middle once they are sorted, the upper one of the two for an even count. */
  private[scallama] def median: A = values.toIndexedSeq.sorted.apply(values.size / 2)

extension [A](items: IterableOnce[A])
  /** Prepare in order. Once an item is refused, later items do no work. */
  private[scallama] def traverse[E, B](prepare: A => Either[E, B]): Either[E, Vector[B]] =
    val rest = items.iterator
    val done = Vector.newBuilder[B]
    @tailrec def next(): Either[E, Vector[B]] =
      if !rest.hasNext then Right(done.result())
      else prepare(rest.next()) match
        case Left(error) => Left(error)
        case Right(value) =>
          done += value
          next()
    next()

extension [E, A](results: Seq[Either[E, A]])
  /** All the values if every result is one; otherwise the first failure. */
  def sequence: Either[E, Seq[A]] =
    results.foldRight[Either[E, List[A]]](Right(Nil))((result, later) => result.flatMap(value => later.map(value :: _)))

/** A fingerprint of the content of a file. */
def digest(bytes: Array[Byte]): String =
  MessageDigest.getInstance("SHA-256").digest(bytes).map("%02x".format(_)).mkString
