package scallama.model

import scallama.loop
import scallama.backend.Backend
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import java.lang.foreign.{Arena, MemorySegment}

/** Muse Glimmer's DFlash2 draft shares the target's token embeddings and vocabulary projection.
  * `fc` has the columns of the input projection for each of the target layers it reads.
  * Its selector reads just the rows of the predecessor and the candidates from the mapped
  * draft file. Keep that file open for the lifetime of the weights.
  */
private[scallama] final case class DFlashWeights[W](
    fc: Vector[W], encoderNorm: W, outputNorm: W, selector: DFlashWeights.Selector[W], layers: Vector[DFlashWeights.Layer[W]],
)

private[scallama] object DFlashWeights:
  final case class Selector[W](hidden: W, predecessor: TensorInfo, successor: TensorInfo)

  /** The base is one row in stage, tap, channel order, with channels varying fastest. */
  final case class Convolution[W](base: W, projection: W)

  final case class Layer[W](
      attnNorm: W, qNorm: W, kNorm: W, query: W, key: W, value: W, output: W, attnConv: Convolution[W],
      ffnNorm: W, gate: W, up: W, down: W, ffnConv: Convolution[W],
  )

  /** Tensor data alone, before any padding the backend adds. */
  final case class Bytes(stored: Long, uploaded: Long)

  def validate(file: GgufFile, config: DFlashConfig): Bytes =
    val selector = directory(file, config)(Vector(_)).selector
    val stored = file.storedTensors.valuesIterator.map(_.data.byteSize()).sum
    Bytes(stored, stored - selector.predecessor.data.byteSize() - selector.successor.data.byteSize())

  def load(backend: Backend, file: GgufFile, config: DFlashConfig): DFlashWeights[backend.Weight] =
    val draft = directory(file, config)(byLayer(_, config))
    import backend.weight
    def conv(c: Convolution[TensorInfo]): Convolution[backend.Weight] = Convolution(weight(c.base), weight(c.projection))
    val s = draft.selector
    val selector = Selector(weight(s.hidden), s.predecessor, s.successor)
    val layers = draft.layers.map { l =>
      Layer(weight(l.attnNorm), weight(l.qNorm), weight(l.kNorm), weight(l.query), weight(l.key), weight(l.value), weight(l.output),
        conv(l.attnConv), weight(l.ffnNorm), weight(l.gate), weight(l.up), weight(l.down), conv(l.ffnConv))
    }
    DFlashWeights(draft.fc.map(weight), weight(draft.encoderNorm), weight(draft.outputNorm), selector, layers)

  /** The columns that multiply each target layer, as matrices of their own. A quantized row can only
    * be cut between two of its blocks.
    */
  private def byLayer(fc: TensorInfo, config: DFlashConfig): Vector[TensorInfo] =
    require(config.dim % fc.tpe.blockElems == 0, s"$fc cannot be cut into columns of ${config.dim}")
    val (row, part) = (fc.tpe.byteSize(fc.cols), fc.tpe.byteSize(config.dim))
    config.taps.indices.toVector.map { k =>
      val data = Arena.ofAuto().allocate(part * fc.rows, 64)
      loop(fc.rows)(r => MemorySegment.copy(fc.data, r * row + k * part, data, r * part, part))
      fc.copy(name = s"fc.$k", shape = IArray(fc.rows, config.dim), data = data)
    }

  /** Check every descriptor before the first upload. GGUF has already checked alignment and
    * whole blocks per row. The CPU reference can also read a draft stored entirely in F32.
    */
  private def directory(file: GgufFile, config: DFlashConfig)(split: TensorInfo => Vector[TensorInfo]): DFlashWeights[TensorInfo] =
    import GgmlType.{BF16, F32, Q4_K}
    import config.{convDim, dim, featureDim, headDim, hidden, kvDim, qDim, rank, vocab}
    val plain = file.tensorOpt("fc.weight").exists(_.tpe == F32)
    val names = Set.newBuilder[String]
    def tensor(name: String, format: GgmlType, shape: Int*): TensorInfo =
      val t = file.tensorOpt(name).getOrElse(throw IllegalArgumentException(s"missing DFlash tensor '$name' in ${file.path}"))
      val expected = if plain then F32 else format
      require(t.shape.sameElements(shape) && t.tpe == expected, s"unexpected $t, expected ${shape.mkString("[", "×", "]")} $expected")
      require(t.elems <= Int.MaxValue, s"$name has too many elements for a backend weight")
      names += name
      t

    def layer(i: Int): Layer[TensorInfo] =
      def w(name: String, format: GgmlType, shape: Int*): TensorInfo = tensor(s"blk.$i.$name.weight", format, shape*)
      def conv(part: String): Convolution[TensorInfo] =
        val base = tensor(s"blk.$i.${part}_conv_base", F32, 2, 2, dim)
        Convolution(base.asRow, w(s"${part}_conv_proj", BF16, convDim, dim))
      Layer(
        w("attn_norm", F32, dim), w("attn_q_norm", F32, headDim), w("attn_k_norm", F32, headDim),
        w("attn_q", Q4_K, qDim, dim), w("attn_k", Q4_K, kvDim, dim), w("attn_v", Q4_K, kvDim, dim),
        w("attn_output", Q4_K, dim, qDim), conv("attn"), w("ffn_norm", F32, dim),
        w("ffn_gate", Q4_K, hidden, dim), w("ffn_up", Q4_K, hidden, dim), w("ffn_down", Q4_K, dim, hidden), conv("ffn"),
      )

    val fc = tensor("fc.weight", Q4_K, dim, featureDim)
    val encoderNorm = tensor("enc.output_norm.weight", F32, dim)
    val outputNorm = tensor("output_norm.weight", F32, dim)
    val selector = Selector(tensor("selector_hidden.weight", BF16, rank, dim),
      tensor("selector_predecessor.weight", BF16, vocab, rank), tensor("selector_successor.weight", BF16, vocab, rank))
    val layers = Vector.tabulate(config.layers)(layer)
    val expected = names.result()
    for name <- file.storedTensors.keysIterator do require(expected(name), s"unsupported DFlash tensor $name")
    DFlashWeights(split(fc), encoderNorm, outputNorm, selector, layers)
