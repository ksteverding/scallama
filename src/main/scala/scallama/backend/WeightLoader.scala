package scallama.backend

import scallama.loop
import scala.annotation.unroll
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}

/** Loads tensors from a file onto a backend in the shapes and formats that its operations take.
  * This is for parts of a model, such as image and audio encoders and what a family has beside
  * its layers, whose files store them in other formats.
  */
final class WeightLoader[B <: Backend](val backend: B, file: GgufFile, @unroll temporary: Boolean = false, @unroll buffers: Long = 0L):
  import backend.Weight

  private def native(bytes: Long): MemorySegment = Arena.ofAuto().allocate(bytes, 64)

  /** A matrix as 32-bit floats, whatever the file stores. */
  def float32(name: String): Weight =
    val t = file.tensor(name)
    if t.tpe == GgmlType.F32 then backend.weight(t) else matrix(name, t.shape, Dequant.all(t))

  /** A matrix as the file stores it, which must have this shape. */
  def matrix(name: String, rows: Int, cols: Int): Weight =
    val t = file.tensor(name)
    require(t.shape.sameElements(Seq(rows, cols)), s"$name is ${t.shape.mkString("[", "×", "]")}, where the model needs [$rows×$cols]")
    backend.weight(t)

  /** A tensor as `rows × cols` floats, whatever shape the file gives to that many values. */
  def floats(name: String, rows: Int, cols: Int): Weight =
    val t = file.tensor(name)
    require(t.elems == rows.toLong * cols, s"$name is ${t.shape.mkString("[", "×", "]")}, where the model needs $rows × $cols values")
    val shape = if rows == 1 then IArray(cols) else IArray(rows, cols)
    if t.tpe == GgmlType.F32 then backend.weight(TensorInfo(name, shape, GgmlType.F32, t.data)) else matrix(name, shape, Dequant.all(t))

  /** Values as a matrix of 32-bit floats of the given shape. */
  def matrix(name: String, shape: IArray[Int], values: Array[Float]): Weight = WeightLoader.matrix(backend)(name, shape, values)

  private def checkRows(t: TensorInfo, first: Int, rows: Int): Unit =
    require(first >= 0 && rows >= 0 && first.toLong + rows <= t.rows, s"${t.name} has ${t.rows} rows for $rows rows at $first")

  /** Rows `firstRow until firstRow + rows` of a matrix in float16, which the batched products
    * take directly. `transposed` exchanges rows and columns.
    */
  def half(t: TensorInfo, firstRow: Int, rows: Int, transposed: Boolean = false): Weight =
    checkRows(t, firstRow, rows)
    val cols   = Math.toIntExact(t.elems / t.rows)
    val values = new Array[Float](Math.multiplyExact(rows, cols))
    Dequant.range(t, firstRow.toLong * cols, values.length, values, 0)
    val (r, c) = if transposed then (cols, rows) else (rows, cols)
    val seg    = native(values.length * 2L)
    loop(values.length) { i =>
      val from = if transposed then (i % c) * cols + i / c else i
      seg.setAtIndex(ValueLayout.JAVA_SHORT, i, java.lang.Float.floatToFloat16(values(from)))
    }
    backend.weight(TensorInfo(t.name, IArray(r, c), GgmlType.F16, seg))

  /** A vision product can use stored GGUF rows directly on a mapped processor backend. */
  def product(t: TensorInfo, first: Int, rows: Int, transposed: Boolean = false): Weight = backend match
    case cpu: CpuBackend if cpu.mappedProducts && !transposed && t.shape.length == 2 && t.cols % t.tpe.blockElems == 0 =>
      backend.weight(slice(t, first, rows))
    case _ => half(t, first, rows, transposed)

  private def slice(t: TensorInfo, first: Int, rows: Int): TensorInfo =
    checkRows(t, first, rows)
    val stride = t.tpe.byteSize(t.cols)
    t.copy(shape = IArray(rows, t.cols), data = t.data.asSlice(first * stride, rows * stride))

  // The file may also include a decoder and other projectors. Only the vision blocks and the
  // mergers run through VisionTransformer.Linear, so only they share the temporary upload
  // space.
  private def shareable(t: TensorInfo): Boolean =
    val name = t.name
    t.shape.length == 2 && (t.tpe == GgmlType.F16 || t.tpe == GgmlType.BF16) &&
      (name.startsWith("v.blk.") || name.startsWith("v.deepstack.") || name.startsWith("v.merger.linear_fc") ||
        name == "mm.0.weight" || name == "mm.1.weight" || name == "mm.2.weight")

  private lazy val stage =
    val matrices = file.tensors.valuesIterator.filter(shareable).toList
    def largestPart(t: TensorInfo) = if t.name.endsWith(".attn_qkv.weight") then t.data.byteSize() / 3 else t.data.byteSize()
    backend.imageStage(matrices.map(_.data.byteSize()).sum, matrices.map(largestPart).maxOption.getOrElse(0L), temporary, buffers)

  /** Whether image products share a temporary upload buffer to leave room for experts. */
  private[scallama] def stagesImages: Boolean = stage.isDefined

  /** The matrix of a vision block. If it stays resident, it is loaded once. Otherwise it is
    * uploaded just before the product. A joint QKV matrix is consumed a third at a time. With
    * `gains`, every row of `t`, which makes one value of the output, is multiplied by its own
    * gain.
    */
  def imageProduct(t: TensorInfo, first: Int, rows: Int, gains: Option[Array[Float]] = None): () => Weight =
    val from = gains.fold(t)(scaled(t, _))
    stage.filter(_ => shareable(t)) match
      case Some(upload) =>
        val stored = slice(from, first, rows)
        () => upload(stored)
      case None =>
        val resident = product(from, first, rows)
        () => resident

  /** `t` in half precision with each row multiplied by its gain, in host memory. */
  private def scaled(t: TensorInfo, gains: Array[Float]): TensorInfo =
    require(gains.length == t.rows, s"${t.name} has ${t.rows} rows for ${gains.length} gains")
    val values = Dequant.all(t)
    val seg    = native(values.length * 2L)
    loop(values.length)(i => seg.setAtIndex(ValueLayout.JAVA_SHORT, i, java.lang.Float.floatToFloat16(values(i) * gains(i / t.cols))))
    t.copy(shape = IArray(t.rows, t.cols), tpe = GgmlType.F16, data = seg)

  def half(name: String): Weight =
    val t = file.tensor(name)
    half(t, 0, t.rows)

  /** A row of 32-bit floats: a bias, or the gain of a normalization. */
  def vector(values: Array[Float]): Weight = matrix("vector", IArray(values.length), values)
  def vector(name: String): Weight        = vector(Dequant.all(file.tensor(name)))

  /** A gain of ones, for normalizations that have none. */
  def ones(width: Int): Weight = vector(Array.fill(width)(1f))

object WeightLoader:
  /** Values as a matrix of 32-bit floats of the given shape, on `backend`. */
  def matrix(backend: Backend)(name: String, shape: IArray[Int], values: Array[Float]): backend.Weight =
    val seg = Arena.ofAuto().allocate(values.length * 4L, 64)
    seg.copyFrom(MemorySegment.ofArray(values))
    backend.weight(TensorInfo(name, shape, GgmlType.F32, seg))
