package scallama.gguf

import scala.collection.immutable.VectorMap

/** The factors of NVFP4 matrices. A scale in a block of NVFP4 has eight bits and cannot be
  * small enough for a weight, so a file has a tensor `X.scale` beside `X.weight`: one F32
  * factor for all its values, or one for each expert. The rest of the engine sees the factors
  * as part of the matrix, with no tensor for them. (`X.input_scale`, for engines that round
  * the input to eight bits of floating point, changes no product and is not read.)
  */
private[scallama] object Factors:
  def joined(tensors: VectorMap[String, TensorInfo]): VectorMap[String, TensorInfo] =
    val factors = for
      (name, tensor) <- tensors if tensor.tpe == GgmlType.NVFP4
      scale          <- tensors.get(name.stripSuffix("weight") + "scale")
    yield name -> checkedFactor(tensor, scale)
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
    do throw IllegalArgumentException(s"the file has a factor, ${factor.name}, for $matrix: the engine reads such factors of NVFP4 matrices only")
