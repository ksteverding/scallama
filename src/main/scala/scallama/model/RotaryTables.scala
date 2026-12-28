package scallama.model

import scallama.gguf.{Dequant, GgufFile, TensorInfo}

/** The rotation for each position of each rotary pair: `base^(-2i/n)` for the `n` components
  * that turn, times the layer's scale of positions, divided by the file's per-frequency
  * factors where they apply (context scaling in Llama 3, the global layers of Gemma 4).
  * The pairs that do not turn get nothing. There is one array for each distinct geometry, so
  * backends can recognize a table by its identity.
  *
  * @param positions the most positions a conversation may reach
  * @param prepare   called once for each table
  */
private[model] final class RotaryTables(gguf: GgufFile, config: ModelConfig, positions: Int)(prepare: Array[Double] => Unit):
  import config.*

  def apply(shape: AttentionShape): Array[Double] = tables(geometry(shape))

  /** A shape with the parts that do not matter here removed. */
  private def geometry(shape: AttentionShape): AttentionShape = shape.copy(kvHeads = 0, window = 0, borrowed = None)

  private val tables: Map[AttentionShape, Array[Double]] =
    // Phi's long-context files hold two sets, and the conversation's reach chooses between them.
    val pairs = attention.filter(_.ropeFactors).map(s => s.rotated.getOrElse(s.headDim) / 2).maxOption.getOrElse(0)
    def readFactors(t: TensorInfo): Array[Float] =
      require(t.elems >= pairs, s"${t.name} has ${t.elems} divisors for $pairs rotary pairs")
      val values = Dequant.all(t)
      require(values.forall(v => v > 0 && v.isFinite), s"${t.name} must contain positive finite rotary divisors")
      values
    val factors = longRope match
      case Some(rope) =>
        val sets = Seq(LongRope.Short, LongRope.Long).map(name => name -> readFactors(gguf.tensor(name))).toMap
        Some(sets(rope.divisors(positions)))
      case None => gguf.tensorOpt("rope_freqs.weight").filter(_ => pairs > 0).map(readFactors)
    attention.map(geometry).distinct.map { geometry =>
      import geometry.*
      val divisors = if ropeFactors then factors else None
      require(ropeBase.isFinite && ropeBase > 0 && (yarn.isEmpty || ropeBase != 1f), s"invalid rotary frequency base $ropeBase")
      val table = geometry.frequencies(divisors, yarn)
      prepare(table)
      geometry -> table
    }.toMap
