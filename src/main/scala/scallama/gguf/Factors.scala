package scallama.gguf

import scala.collection.immutable.VectorMap

/** The factors of NVFP4 matrices. A scale in a block of NVFP4 has eight bits and cannot be
  * small enough for a weight, so a file has a tensor `X.scale` beside `X.weight`: one F32
  * factor for all its values, or one for each expert. The rest of the engine sees the factors
  * as part of the matrix, with no tensor for them. (`X.input_scale`, for engines that round
  * the input to eight bits of floating point, changes no product and is not read.)
  */
private[scallama] object Factors:
  private val Table = "per_layer_token_embd.weight"
  private val Scale = "per_layer_token_embd.scale"

  /** Whether `tensors` hold the table in a format that has a scale, and not the scale. An NVFP4
    * matrix may do without one, but then the scale can be in another part of the file.
    */
  private[gguf] def missingScale(tensors: VectorMap[String, TensorInfo]): Boolean =
    tensors.get(Table).exists(t => t.tpe == GgmlType.F8_E4M3 || t.tpe == GgmlType.NVFP4) && !tensors.contains(Scale)

  /** The only signed FP8 weights supported are the rows of a mapped n-gram table.
    * A single F32 scale multiplies every value after decoding.
    */
  private def tableScale(tensor: TensorInfo, tensors: VectorMap[String, TensorInfo]): TensorInfo =
    if tensor.name != Table || tensor.shape.length != 2 then
      throw GgufError(s"$tensor: F8_E4M3 is supported only for the two-dimensional $Table")
    val scale = tensors.getOrElse(Scale, throw GgufError(s"$tensor needs $Scale: give the complete file with the table and its scale"))
    if scale.tpe != GgmlType.F32 || scale.elems != 1 || !Dequant.all(scale)(0).isFinite then
      throw GgufError(s"$tensor needs one finite F32 value in $Scale")
    scale

  def joined(tensors: VectorMap[String, TensorInfo]): VectorMap[String, TensorInfo] =
    val factors = for
      (name, tensor) <- tensors
      scale <- tensor.tpe match
        case GgmlType.NVFP4   => tensors.get(name.stripSuffix("weight") + "scale").map(checkedFactor(tensor, _))
        case GgmlType.F8_E4M3 => Some(tableScale(tensor, tensors))
        case _                => None
    yield name -> scale
    if factors.isEmpty then tensors
    else
      val without = tensors.removedAll(factors.values.map(_.name))
      without.map((name, tensor) => name -> factors.get(name).fold(tensor)(scale => attach(tensor, scale)))

  private def checkedFactor(tensor: TensorInfo, scale: TensorInfo): TensorInfo =
    def perMatrix = tensor.shape.length == 3 && scale.elems == tensor.shape(0)
    if scale.tpe != GgmlType.F32 || (scale.elems != 1 && !perMatrix) then
      throw GgufError(s"$scale is neither one factor of $tensor nor one for each of its matrices: the file is damaged")
    scale

  private def attach(tensor: TensorInfo, scale: TensorInfo): TensorInfo =
    tensor.copy(factors = Some(IArray.unsafeFromArray(Dequant.all(scale))))

  /** Refuses a model that has a factor nothing multiplies by: one beside a matrix of another
    * format, unless `read` says the model's pass takes it.
    */
  def requireRead(file: GgufFile)(read: TensorInfo => Boolean): Unit =
    for
      factor <- file.tensors.valuesIterator if factor.name.endsWith(".scale") && !read(factor)
      matrix <- file.tensorOpt(factor.name.stripSuffix("scale") + "weight")
    do throw IllegalArgumentException(s"the file has a factor, ${factor.name}, for $matrix: the engine reads such factors for NVFP4 matrices and F8_E4M3 tables")
