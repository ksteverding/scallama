package scallama.model

import scallama.backend.DeltaShape
import scallama.gguf.{GgufFile, MetaValue}

/** The gated delta rule keeps value head r*K+k with key k.
  *
  * A turned output projection in Bonsai 2.5 reads the R heads of each key together, in the
  * order k*R+r. The signs and the Hadamard blocks refer to that grouped order.
  */
private[scallama] object GroupedValues:
  private val Key = "prism.hadamard.gdn_v_grouped"

  def enabled(file: GgufFile): Boolean = file.metadata.get(Key) match
    case None => false
    case Some(MetaValue.Bool(flag)) => flag
    case _ => throw IllegalArgumentException(s"$Key must be a boolean")

  def permutation(file: GgufFile, delta: Option[DeltaShape]): Option[DeltaShape] =
    delta.filter(s => enabled(file) && s.keyHeads > 1 && s.valueHeads > s.keyHeads)

  def check(file: GgufFile, arch: Architecture, delta: Option[DeltaShape], recurrent: IArray[Boolean]): Unit =
    if enabled(file) then
      require(arch == Architecture.Qwen35 && delta.isDefined, s"$Key needs Qwen3.5 linear attention")
      checkHadamard(file)
      for shape <- delta do
        checkShape(shape)
        checkTensors(file, shape, recurrent.indices.filter(recurrent(_)))

  private def checkHadamard(file: GgufFile): Unit =
    val version = file.get[Int]("prism.hadamard.version")
    val tied = file.metadata.get("prism.hadamard.tied_output").getOrElse(MetaValue.Bool(false))
    require((version.contains(1) && tied == MetaValue.Bool(false)) ||
      (version.contains(2) && tied == MetaValue.Bool(true) && file.tensorOpt("output.weight").isEmpty),
      s"$Key needs Hadamard version 1 or version 2 with a tied output")
    val inverse = "prism.hadamard.inverse_weight_names"
    require(!file.metadata.contains(inverse) || file.get[IArray[String]](inverse).isDefined, s"$Key needs a list of inverse weight names")

  private def checkShape(shape: DeltaShape): Unit =
    import shape.*
    require(keyHeads > 0 && valueHeads > 0 && valueHeads % keyHeads == 0 && headDim > 0 &&
      2L * keyHeads + valueHeads <= Int.MaxValue / headDim && valueHeads.toLong * headDim * headDim <= Int.MaxValue &&
      (kernel - 1L) * mixedDim <= Int.MaxValue, s"$Key cannot group $valueHeads value heads on $keyHeads keys of width $headDim")

  /** @param layers the layers with linear attention */
  private def checkTensors(file: GgufFile, shape: DeltaShape, layers: Seq[Int]): Unit =
    import shape.*
    val names = file.get[IArray[String]]("prism.hadamard.weight_names").fold(Set.empty[String])(_.toSet)
    require(file.get[Int]("prism.hadamard.block_size").isDefined && layers.exists(i => names(s"blk.$i.ssm_out.weight")),
      s"$Key needs a turned ssm_out.weight")
    for i <- layers do
      def checkTensor(name: String, dims: Int*): Unit =
        val t = file.tensor(s"blk.$i.$name")
        require(t.shape.sameElements(dims), s"$Key needs ${t.name} of shape ${dims.mkString(" × ")}")
      checkTensor("ssm_out.weight", file[Int]("qwen35.embedding_length"), valueDim)
      checkTensor("ssm_conv1d.weight", mixedDim, kernel)
      checkTensor("ssm_norm.weight", headDim)
      checkTensor("ssm_dt.bias", valueHeads)
      checkTensor("ssm_a", valueHeads)

  /** The source row for each head in a batch. Every layer uses the same prefix of this table. */
  def order(shape: DeltaShape, batch: Int): Array[Int] =
    val keys = shape.keyHeads
    val values = shape.valueHeads
    val repeats = values / keys
    Array.tabulate(Math.multiplyExact(batch, values)) { i =>
      val head = i % values
      i - head + (head % repeats) * keys + head / repeats
    }
