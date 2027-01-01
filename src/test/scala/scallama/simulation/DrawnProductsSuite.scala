package scallama.simulation

import java.lang.foreign.{Arena, ValueLayout}
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Sizes, SoftCard}
import scallama.properties.Draw
import scallama.Fixtures.randomVector
import scallama.cuda.CudaBackend
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.model.DeviceNeeds

/** Products of matrices of every weight type with inputs of any number and size, by every way that the card has
  * for them, against sums in double precision. How far a product may be off follows from what its way rounds.
  */
class DrawnProductsSuite extends CardSuite, DrawnCases:
  // The first case with a shape compiles its kernels.
  override val cardLimit = 10.minutes

  /** So many inputs share a scale where the card rounds them to eight bits. */
  private val Group = 32

  /** @param weightPower the power of two in the scales of an MXFP4 matrix; the other types have scales of 16 bits
    * @param inputPowers the power of two of each group of inputs
    * @param before      so many matrices of its size lie before it, as in a set of experts
    * @param anywhere    a float16 matrix starts at any address of such a number, which its kernels for exact products take
    */
  private final case class Product(tpe: GgmlType, rows: Int, cols: Int, n: Int, weightPower: Int, inputPowers: Seq[Int], seed: Long, before: Int, anywhere: Boolean):
    private lazy val weight: TensorInfo =
      val made = ExpertFixture.quantized("w", IArray(rows, cols), tpe, seed)
      if tpe == GgmlType.MXFP4 then
        for block <- 0 until rows * cols / tpe.blockElems do
          made.data.set(ValueLayout.JAVA_BYTE, block.toLong * tpe.blockBytes, (127 + weightPower - block % 3).toByte)
      made
    private lazy val inputs: Array[Float] =
      randomVector(n * cols, seed + 1).zipWithIndex.map((x, i) => Math.scalb(x, inputPowers(i / Group % inputPowers.size)))

    /** How far it starts behind an aligned address. */
    private def lead: Int = if anywhere && tpe == GgmlType.F16 then 2 * before else (before * weight.data.byteSize % 16).toInt

    private def placed(card: CudaBackend): card.Weight =
      val whole = card.weight(weight)
      if lead == 0 || whole.tpe != tpe || weight.factors.nonEmpty then whole
      else
        val bytes = weight.data.byteSize
        val moved = Arena.global().allocate(Sizes.aligned(lead + bytes, 2), 64)
        moved.asSlice(lead, bytes).copyFrom(weight.data)
        whole.copy(ptr = card.weight(TensorInfo("moved", IArray(1, Math.toIntExact(moved.byteSize / 2)), GgmlType.F16, moved)).ptr + lead)

    def wrong(card: CudaBackend, exact: Boolean): Option[String] =
      val out = card.alloc(n * rows)
      val x   = card.alloc(inputs.length)
      card.write(x, inputs, inputs.length)
      card.matmul(x, n)(placed(card) -> out)
      val got = new Array[Float](n * rows)
      card.read(out, 0, got)
      val decoded = new Array[Float](cols)
      val wrong = for
        row <- (0 until rows).iterator
        _ = Dequant.row(weight, row, decoded, 0)
        i <- 0 until n
        (sum, size, step) = summed(decoded, i)
        // Sums at the ends of the range of a float are no matter of rounding.
        if size > Range._1 && size < Range._2
        most = size * (if exact then (cols + 2) * Ulp else Half) + (if exact then 0 else step)
        off = (got(i * rows + row) - sum).abs
        if !(off <= most)
      yield s"row $row of input $i is ${got(i * rows + row)} and not $sum, more than $most off"
      wrong.nextOption()

    /** The product, the sum of its parts without their signs, and how far the inputs' rounding to eight bits can move it. */
    private def summed(row: Array[Float], input: Int): (Double, Double, Double) =
      var (sum, size, step) = (0.0, 0.0, 0.0)
      for group <- 0 until cols / Group do
        var (largest, weights) = (0.0, 0.0)
        for i <- group * Group until (group + 1) * Group do
          val x = inputs(input * cols + i).toDouble
          sum += row(i) * x
          size += (row(i) * x).abs
          largest = largest.max(x.abs)
          weights += row(i).abs
        step += weights * largest / 254
      (sum, size, step)

  /** Within these a float holds a sum with all its digits. */
  private val Range = (Math.scalb(1.0, -124), Math.scalb(1.0, 126))
  private val Ulp   = Math.scalb(1.0, -23)
  /** Weights, scales and inputs may each be rounded to float16. */
  private val Half  = 3 * Math.scalb(1.0, -11)

  /** The power of two of the largest inputs whose scales the kernels take as they are (`bounded_i8_scale`). */
  private val LargestInput = 105

  private val Types = GgmlType.values.toSeq
  /** Whether products by `way` take inputs and scales of any size. The others go through float16, which ends at
    * 65,504 (docs/tuning.md), and so do types that have no kernel by this way.
    */
  private def reaches(tpe: GgmlType, exact: Boolean, way: Option[String]): Boolean =
    val packed = DeviceNeeds.nativeFormats(tpe) && tpe.blockElems > 1
    exact && DeviceNeeds.nativeFormats(tpe) || packed && (way.contains("rows") || way.contains("tiles") && !Set(GgmlType.Q2_K, GgmlType.Q3_K)(tpe))

  private def product(exact: Boolean, way: Option[String])(number: Int, draw: Draw): Product =
    val tpe  = Types(number % Types.size)
    val cols = 256 * draw.between(1, 4)
    // Ordinary sizes, and products near both ends of what a float can hold.
    val level  = if reaches(tpe, exact, way) then draw.pick(Seq(0, 0, 0, -112, -90, 80, 95)) else 0
    val weight = if tpe == GgmlType.MXFP4 && level != 0 then draw.between(-120, 120).max(level - LargestInput).min(level + 120) else -7
    val apart  = if draw.chance(30) then 6 else 0
    Product(tpe, draw.nearSeam(1, 330, Seq(32, 64, 128, 256)), cols, draw.nearSeam(1, 140, Seq(8, 9, 16, 32, 64, 128)), weight,
      Seq.fill(cols / Group)((if tpe == GgmlType.MXFP4 then level - weight else level) + draw.between(-apart, apart)), number * 1000L, draw.below(8), anywhere = exact)

  for
    (name, exact, way) <- Seq(("as the engine chooses", false, None), ("exact", true, None)) ++
      Seq("rows", "tiles", "larger-tiles", "half-tiles", "float16").map(way => (s"by $way", false, Some(way)))
    kind <- if exact || way.isDefined then SoftCard.kinds.take(1) else SoftCard.kinds
  do
    test(s"products of any type and shape $name are the sums they stand for${kind.fold("")(k => s", card $k")}") {
      SoftCard.as(kind) {
        Using.resource(CudaBackend(exact = exact, productsBy = way))(card => check(6 * Types.size)(product(exact, way))(_.wrong(card, exact)))
      }
    }
