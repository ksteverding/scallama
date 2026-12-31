package scallama.model

import scala.reflect.ClassTag
import java.util.Arrays

/** How a model reads the rows of a source. */
enum Reading:
  /** One after the other, like text. */
  case InOrder

  /** As one: every row also attends to the rows after it, so all rows have to be evaluated in
    * one pass (an image, for some families).
    */
  case Together

/** The number of a source other than text that provides rows of a model's input: an image, a
  * segment of audio. Besides the number, it says how the rows are read.
  */
opaque type SourceId = Int

object SourceId:
  /** Most rows one source can have. */
  val MaxRows = 4096

  /** Number of distinct source numbers for each reading kind. */
  val Count: Int = 1 << 18

  def apply(number: Int, reading: Reading): SourceId =
    require(number >= 0 && number < Count, s"source number $number is outside [0, $Count)")
    number + (if reading == Reading.InOrder then Count else 0)

  extension (source: SourceId) def reading: Reading = if source >= Count then Reading.InOrder else Reading.Together

// Both opaque types in this file are numbers underneath, and this file treats them as numbers.

/** One row of a model's input: a token of the vocabulary, or a row of a source.
  *
  * An input is an `Int` underneath, so a prompt is a plain array of numbers. It can be compared
  * with what a sequence already holds at no cost. The type keeps the two kinds apart and keeps
  * the encoding in one place.
  */
opaque type Input = Int

object Input:
  given ClassTag[Input]        = ClassTag.Int
  given CanEqual[Input, Input] = CanEqual.derived

  def token(id: Int): Input =
    require(id >= 0, s"token ids are not negative: $id")
    id

  def row(source: SourceId, index: Int): Input =
    require(index >= 0 && index < SourceId.MaxRows, s"a source has rows 0 to ${SourceId.MaxRows - 1}, not $index")
    -(1 + source * SourceId.MaxRows + index)

  /** Returns the same array of token ids, seen as inputs. */
  def tokens(ids: Array[Int]): Array[Input] =
    require(ids.forall(_ >= 0), "token ids must be nonnegative")
    ids

  private[scallama] def samePrefix(left: Array[Input], right: Array[Input], count: Int): Boolean =
    Arrays.equals(left, 0, count, right, 0, count)

  /** How many inputs the two arrays have in common at the start. */
  private[scallama] def commonPrefix(left: Array[Input], right: Array[Input]): Int =
    val shorter = left.length.min(right.length)
    val at = Arrays.mismatch(left, 0, shorter, right, 0, shorter)
    if at < 0 then shorter else at

  extension (input: Input)
    def isToken: Boolean = input >= 0

    /** The token's id, or a negative number that names the row of a source. */
    private[scallama] def number: Int = input

    /** Passes the input to one of two functions: the token id, or the source and the row. */
    inline def fold[A](inline token: Int => A)(inline row: (SourceId, Int) => A): A =
      if input >= 0 then token(input)
      else
        val packed = -input - 1
        row(packed / SourceId.MaxRows, packed % SourceId.MaxRows)

    /** The source, if the input is a row of one. */
    def source: Option[SourceId] = input.fold(_ => Option.empty[SourceId])((source, _) => Some(source))

    /** The source whose rows have to stay in one pass with this input, if the input belongs to one. */
    def block: Option[SourceId] = input.source.filter(SourceId.reading(_) == Reading.Together)

  private[model] def passes(inputs: Array[Input], limit: Int => Int): Iterator[Array[Input]] =
    Iterator.unfold(0)(from => Option.when(from < inputs.length) {
      val end = from + passLength(inputs, from, limit(inputs.length - from))
      inputs.slice(from, end) -> end
    })

  /** How many of `inputs` from `from` on to take for a pass of at most `limit` rows, without
    * ending inside a block.
    *
    * The count is fewer than `limit` when the pass stops before a block. It can be more than
    * `limit` when the block is at the start of the pass, because then the whole block is taken
    * even if it is longer than `limit`.
    */
  def passLength(inputs: Array[Input], from: Int, limit: Int): Int =
    def together(i: Int, j: Int): Boolean = inputs(i).block.exists(inputs(j).block.contains)
    val end = from + limit
    if end >= inputs.length || !together(end - 1, end) then Math.min(inputs.length - from, limit)
    else
      val blockStart = end - Iterator.iterate(end - 1)(_ - 1).takeWhile(i => i >= from && together(i, end)).size
      if blockStart > from then blockStart - from
      else limit + Iterator.from(end).takeWhile(i => i < inputs.length && together(i, from)).size

/** The rows of a source, one after the other, each [[ModelConfig.inputWidth]] wide.
  *
  * @param columns for a picture read in order, how many rows make one row of the picture;
  *                0 for anything else
  */
final case class Rows(values: Array[Float], columns: Int = 0)

/** Where the rows of each source are found. */
type Sources = SourceId => Rows

object Sources:
  val none: Sources = source => throw IllegalArgumentException(s"no input rows were given for source $source")

final case class ContextOverflow(needed: Int, available: Int)
    extends RuntimeException(s"prompt needs $needed tokens but the context holds $available")
