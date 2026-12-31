package scallama.model

import scallama.backend.Backend
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}

/** Weights of Inkling 2 Mini's DSpark drafter. It borrows the target's unpadded token
  * embeddings and output projection. `markov.w1` stays in the mapped draft file because each
  * proposal reads only one predecessor row; keep that file open for the lifetime of the weights.
  */
private[scallama] final case class DSparkWeights[W](
    tokenEmbdNorm: W,
    outputNorm: W,
    maskEmbd: TensorInfo,
    markov: DSparkWeights.Markov[W],
    layers: Vector[DSparkWeights.Layer[W]],
)

private[scallama] object DSparkWeights:
  final case class Markov[W](
      ctxMix: IArray[Float],
      ctxNorm: W,
      jointProj: W,
      jointBias: W,
      w1: TensorInfo,
      w2: W,
      w2Bias: W,
  )

  final case class Layer[W](
      ctxMix: IArray[Float],
      ctxNorm: W,
      attnNorm: W,
      qNorm: W,
      kNorm: W,
      kCtxNorm: W,
      kCtx: W,
      vCtx: W,
      query: W,
      key: W,
      value: W,
      output: W,
      ffnNorm: W,
      gate: W,
      up: W,
      down: W,
  )

  /** Tensor data alone, before any padding the backend adds. */
  final case class Bytes(stored: Long, uploaded: Long)

  def validate(file: GgufFile, config: DSparkConfig): Bytes =
    val draft = directory(file, config)
    val stored = file.storedTensors.valuesIterator.map(_.data.byteSize()).sum
    val hostOnly = draft.markov.w1.data.byteSize() + draft.maskEmbd.data.byteSize() +
      (config.layers + 1L) * config.taps.size * 4L
    Bytes(stored, stored - hostOnly)

  def load(backend: Backend, file: GgufFile, config: DSparkConfig): DSparkWeights[backend.Weight] =
    val draft = directory(file, config)
    import backend.weight
    val m = draft.markov
    val markov = Markov(m.ctxMix, weight(m.ctxNorm), weight(m.jointProj), weight(m.jointBias), m.w1, weight(m.w2), weight(m.w2Bias))
    val layers = draft.layers.map { l =>
      Layer(
        l.ctxMix, weight(l.ctxNorm), weight(l.attnNorm), weight(l.qNorm), weight(l.kNorm), weight(l.kCtxNorm),
        weight(l.kCtx), weight(l.vCtx), weight(l.query), weight(l.key), weight(l.value), weight(l.output),
        weight(l.ffnNorm), weight(l.gate), weight(l.up), weight(l.down),
      )
    }
    DSparkWeights(weight(draft.tokenEmbdNorm), weight(draft.outputNorm), draft.maskEmbd, markov, layers)

  /** Check every descriptor before the first upload. A CPU reference fixture can store all
    * weights in F32; published files store matrices in BF16 and norms, biases and mixes in F32.
    */
  private def directory(file: GgufFile, config: DSparkConfig): DSparkWeights[TensorInfo] =
    import GgmlType.{BF16, F32}
    import config.{blockSize, dim, headDim, hidden, jointIn, jointOut, kvDim, qDim, rank, taps, vocab}
    val plain = file.tensorOpt("blk.0.attn_q.weight").exists(_.tpe == F32)
    val names = Set.newBuilder[String]

    def tensor(name: String, format: GgmlType, shape: Int*): TensorInfo =
      val t = file.tensorOpt(name).getOrElse(throw IllegalArgumentException(s"missing DSpark tensor '$name' in ${file.path}"))
      val expected = if plain then F32 else format
      require(t.shape.sameElements(shape) && t.tpe == expected, s"unexpected $t, expected ${shape.mkString("[", "×", "]")} $expected")
      require(t.elems <= Int.MaxValue, s"$name has too many elements for a backend weight")
      names += name
      t

    def mix(name: String): IArray[Float] =
      val t = tensor(name, F32, taps.size)
      val values = Dequant.all(t)
      require(values.forall(_.isFinite), s"$name contains a non-finite mixing coefficient")
      IArray.unsafeFromArray(values)

    def layer(i: Int): Layer[TensorInfo] =
      def w(name: String, format: GgmlType, shape: Int*): TensorInfo = tensor(s"blk.$i.$name.weight", format, shape*)
      Layer(
        ctxMix = mix(s"blk.$i.ctx_mix.weight"),
        ctxNorm = w("ctx_norm", F32, dim),
        attnNorm = w("attn_norm", F32, dim),
        qNorm = w("attn_q_norm", F32, headDim),
        kNorm = w("attn_k_norm", F32, headDim),
        kCtxNorm = w("attn_k_ctx_norm", F32, headDim),
        kCtx = w("attn_k_ctx", BF16, kvDim, dim),
        vCtx = w("attn_v_ctx", BF16, kvDim, dim),
        query = w("attn_q", BF16, qDim, dim),
        key = w("attn_k", BF16, kvDim, dim),
        value = w("attn_v", BF16, kvDim, dim),
        output = w("attn_output", BF16, dim, qDim),
        ffnNorm = w("ffn_norm", F32, dim),
        gate = w("ffn_gate", BF16, hidden, dim),
        up = w("ffn_up", BF16, hidden, dim),
        down = w("ffn_down", BF16, dim, hidden),
      )

    val tokenEmbdNorm = tensor("token_embd_norm.weight", F32, dim)
    val outputNorm    = tensor("output_norm.weight", F32, dim)
    val maskEmbd      = tensor("mask_embd.weight", BF16, blockSize - 1, dim)
    val markov = Markov(
      ctxMix = mix("markov_ctx_mix.weight"),
      ctxNorm = tensor("markov_ctx_norm.weight", F32, dim),
      jointProj = tensor("joint_proj.weight", BF16, jointOut, jointIn),
      jointBias = tensor("joint_proj.bias", F32, jointOut),
      w1 = tensor("markov_w1.weight", BF16, vocab, rank),
      w2 = tensor("markov_w2.weight", BF16, vocab, rank),
      w2Bias = tensor("markov_w2.bias", F32, vocab),
    )
    val layers = Vector.tabulate(config.layers)(layer)
    val expected = names.result()
    for name <- file.storedTensors.keysIterator do require(expected(name), s"unsupported DSpark tensor $name")
    DSparkWeights(tokenEmbdNorm, outputNorm, maskEmbd, markov, layers)
