package scallama.typed

import scallama.{Device, StrictToolFormat}
import scallama.cuda.CudaError

/** One place for each of the [[TypedRules]] where it does not hold, marked at the end of its line, beside
  * places that look alike and are right. A rule that finds nothing here has stopped working.
  */
private object TypedSamples:
  def sized(rows: Int, width: Int): Array[Float] = new Array[Float](rows * width) // UncheckedSize
  def padded(rows: Int, width: Int): Array[Float] = new Array[Float](rows * width + 1) // UncheckedSize
  def checked(rows: Int, width: Int): Array[Float] = new Array[Float](scallama.Sizes.elements(rows, width))
  def constant: Array[Float] = new Array[Float](2 * 16)

  final class Patches(side: Int, most: Int, heads: Int, width: Int, rows: Int):
    private val patch = side * side * 3 // FieldSize
    val channels      = side * 3
    private val cells = scallama.Sizes.elements(side, side)
    val all           = new Array[Float](scallama.Sizes.elements(most, patch)) // NamedSize
    val right         = new Array[Float](scallama.Sizes.elements(most, cells))
    require(heads * width == rows, "heads") // CheckedProduct
    require(rows > 0 && heads * width <= rows, "heads") // CheckedProduct
    require(heads.toLong * width == rows, "heads")

  def widened(rows: Int, width: Int): Long = (rows * width).toLong // LateWidening
  def wide(rows: Int, width: Int): Long = rows.toLong * width

  def recovered(body: => Int): Int =
    try body
    catch case e: CudaError if e.outOfMemory => 0 // BackendFault
  def anyFault(body: => Int): Int =
    try body
    catch case e: RuntimeException if scallama.backend.MemoryFault.allocationFailed(e) => 0

  def native(format: StrictToolFormat): Boolean = format match
    case StrictToolFormat.Gemma => true
    case _ => false // OpenModelMatch
  def offered(format: StrictToolFormat): Either[String, Boolean] = format match
    case StrictToolFormat.Gemma => Right(true)
    case _ => Left("not this one")

  def onCard(device: Device): Boolean = device == Device.Cuda // AutoForgotten
  def onHost(device: Device): Boolean = device == Device.Cpu

  def relative(scores: Array[Float]): Array[Float] = scores.map(s => s - scores.max) // RepeatedAggregate
  def placed(rows: Seq[Int]): Seq[Int] = rows.indices.map(i => rows(i) + rows.sum) // RepeatedAggregate
  def share(parts: IArray[Double]): IArray[Double] = parts.map(p => p / parts.sum) // RepeatedAggregate
  def fromPeak(scores: Array[Float]): Array[Float] =
    val peak = scores.max
    scores.map(s => s - peak)
  def ofEach(rows: Seq[Seq[Int]]): Seq[Int] = rows.map(row => row.max)
  def told(parts: IArray[Double]): IArray[Double] = parts.distinct.map(p => p + 1)
