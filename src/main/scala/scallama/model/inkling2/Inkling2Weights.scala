package scallama.model.inkling2

import scallama.gguf.{Dequant, GgufFile, TensorInfo}
import scallama.sequence

/** One physical layer of the model, as the reference pass reads it. It holds the attention
  * and the routed feed-forward of a layer that sees a window or the whole of what came
  * before, each with the norms, the clips and the residual queries that shape it. Every
  * array holds a tensor's weights flat, in ggml memory order, with the fastest axis (`ne0`)
  * first.
  *
  * Some fields are present only for a windowed layer, and some only for a full layer. These
  * are `Option` fields, and the pass sees them as empty when they are absent. `attnNorm` is
  * present for a windowed layer; the input norms and the convolution projections are present
  * for a full layer. `attnResQuery` is present only on a layer above the first. `expProbsB`
  * is present when a file gives the bias to its layers.
  */
final case class Inkling2Layer(
    attnQ: Array[Float],
    attnK: Array[Float],
    attnV: Array[Float],
    attnOutput: Array[Float],
    attnGate: Array[Float],
    attnQClip: Array[Float],
    attnSinkProj: Array[Float],
    attnRel: Array[Float],
    attnRelBias: Array[Float],
    attnRelClip: Array[Float],
    attnKConv: Array[Float],
    attnVConv: Array[Float],
    attnPostConv: Array[Float],
    ffnPostConv: Array[Float],
    ffnResQuery: Array[Float],
    ffnNorm: Array[Float],
    ffnGateInp: Array[Float],
    /** How many experts this layer routes to, and how wide each expert is. These are the
      * file's own entries for the layer, where the file gives one per layer.
      */
    nExpertUsed: Int,
    nFfExp: Int,
    expertWeightsScale: Float,
    expProbsB: Option[Array[Float]],
    ffnGateUpExps: Array[Float],
    ffnDownExps: Array[Float],
    attnNorm: Option[Array[Float]],
    attnQInpNorm: Option[Array[Float]],
    attnKInpNorm: Option[Array[Float]],
    attnVInpNorm: Option[Array[Float]],
    attnKConvProj: Option[Array[Float]],
    attnVConvProj: Option[Array[Float]],
    attnResQuery: Option[Array[Float]],
)

/** The loop weights of one core layer. `msgQuery` turns the running message into what the
  * layer listens for. `ctrlDown`, `ctrlGain` and `ctrlForget` hold the three gates of each of
  * the four controllers: query, key, value and feed-forward. These gates carry the loop's
  * state along.
  */
final case class Inkling2LoopLayer(
    msgQuery: Array[Float],
    ctrlDown: Array[Array[Float]],
    ctrlGain: Array[Array[Float]],
    ctrlForget: Array[Array[Float]],
)

/** Every tensor of an inkling2_loop file, decoded to floats and checked against the shape
  * that the family requires. It holds the embeddings and the head, one entry per physical
  * layer, and the loop weights of the core layers that the file runs again.
  */
final case class Inkling2Weights(
    config: Inkling2Config,
    tokEmbd: Array[Float],
    tokNorm: Array[Float],
    output: Array[Float],
    outputNorm: Array[Float],
    outputResQuery: Array[Float],
    layers: IndexedSeq[Inkling2Layer],
    loop: IndexedSeq[Inkling2LoopLayer],
)

object Inkling2Weights:
  /** Loads the weights, or returns an error that names the required tensor that is missing or has the wrong shape. */
  def load(gguf: GgufFile, config: Inkling2Config): Either[String, Inkling2Weights] =
    import config.*

    for
      tokEmbd        <- matrix(gguf, "token_embd.weight", vocabPadded, nEmbd)
      tokNorm        <- matrix(gguf, "token_embd_norm.weight", nEmbd)
      output         <- matrix(gguf, "output.weight", vocabPadded, nEmbd)
      outputNorm     <- matrix(gguf, "output_norm.weight", nEmbd)
      outputResQuery <- matrix(gguf, "output_res_query.weight", nEmbd)
      layers         <- (0 until nLayer).map(i => layer(gguf, config, i)).sequence
      loop           <- (coreStart until coreEnd).map(il => loopLayer(gguf, config, il)).sequence
    yield Inkling2Weights(
      config = config,
      tokEmbd = tokEmbd,
      tokNorm = tokNorm,
      output = output,
      outputNorm = outputNorm,
      outputResQuery = outputResQuery,
      layers = layers.toIndexedSeq,
      loop = loop.toIndexedSeq,
    )

  /** Returns the weights of physical layer `i`. The pattern of the file says whether the layer
    * sees a window or everything. Only a layer above the first has residual queries. Only a
    * full layer has input norms for queries, keys and values and projections for the
    * convolutions of keys and values.
    */
  private def layer(gguf: GgufFile, c: Inkling2Config, i: Int): Either[String, Inkling2Layer] =
    import c.*
    val prefix = s"blk.$i."
    val swa    = isSwa(i)
    // The window a layer's relative bias covers: its own window, or the family's extent.
    val extent = if swa then slidingWindow else nRelativeExtent
    // The experts of this layer: how many experts it routes to, how wide each expert is,
    // and how the file scales their weights.
    val used   = nExpertUsed(i)
    val ffExp  = nFfExp(i)
    val scale  = expertWeightsScale

    for
      attnQ        <- matrix(gguf, prefix + "attn_q.weight", nHead * headDim, nEmbd)
      attnK        <- matrix(gguf, prefix + "attn_k.weight", nHeadKv * headDim, nEmbd)
      attnV        <- matrix(gguf, prefix + "attn_v.weight", nHeadKv * headDim, nEmbd)
      attnOutput   <- matrix(gguf, prefix + "attn_output.weight", nEmbd, nHead * headDim)
      attnGate     <- matrix(gguf, prefix + "attn_gate.weight", nHead * headDim, nEmbd)
      attnQClip    <- matrix(gguf, prefix + "attn_q_clip.weight", nHead, headDim)
      attnSinkProj <- matrix(gguf, prefix + "attn_sink_proj.weight", nHead, nEmbd)
      attnRel      <- matrix(gguf, prefix + "attn_rel.weight", nRelative * nHead, nEmbd)
      attnRelBias  <- matrix(gguf, prefix + "attn_rel_bias.weight", extent, nRelative)
      attnRelClip  <- matrix(gguf, prefix + "attn_rel_clip.weight", nHead, nRelative)
      attnKConv    <- matrix(gguf, prefix + "attn_k_conv.weight", nHeadKv * headDim, nConv)
      attnVConv    <- matrix(gguf, prefix + "attn_v_conv.weight", nHeadKv * headDim, nConv)
      attnPostConv <- matrix(gguf, prefix + "attn_post_conv.weight", nEmbd, nConv)
      ffnPostConv  <- matrix(gguf, prefix + "ffn_post_conv.weight", nEmbd, nConv)
      ffnResQuery  <- matrix(gguf, prefix + "ffn_res_query.weight", nEmbd)
      ffnNorm      <- matrix(gguf, prefix + "ffn_norm.weight", nEmbd)
      ffnGateInp   <- matrix(gguf, prefix + "ffn_gate_inp.weight", nExpert, nEmbd)
      expProbsB    <- optional(gguf, prefix + "exp_probs_b.bias", nExpert)
      gateUpExps   <- matrix(gguf, prefix + "ffn_gate_up_exps.weight", nExpert, 2 * ffExp, nEmbd)
      downExps     <- matrix(gguf, prefix + "ffn_down_exps.weight", nExpert, nEmbd, ffExp)
      attnNorm     <- maybe(gguf, prefix + "attn_norm.weight", swa, nEmbd)
      attnQInpNorm <- maybe(gguf, prefix + "attn_q_inp_norm.weight", !swa, nEmbd)
      attnKInpNorm <- maybe(gguf, prefix + "attn_k_inp_norm.weight", !swa, nEmbd)
      attnVInpNorm <- maybe(gguf, prefix + "attn_v_inp_norm.weight", !swa, nEmbd)
      attnKConvProj <- maybe(gguf, prefix + "attn_k_conv_proj.weight", !swa, nConv * nHeadKv, nEmbd)
      attnVConvProj <- maybe(gguf, prefix + "attn_v_conv_proj.weight", !swa, nConv * nHeadKv, nEmbd)
      attnResQuery <- maybe(gguf, prefix + "attn_res_query.weight", i > 0, if swa then 1 else 3, nEmbd)
    yield Inkling2Layer(
      attnQ = attnQ,
      attnK = attnK,
      attnV = attnV,
      attnOutput = attnOutput,
      attnGate = attnGate,
      attnQClip = attnQClip,
      attnSinkProj = attnSinkProj,
      attnRel = attnRel,
      attnRelBias = attnRelBias,
      attnRelClip = attnRelClip,
      attnKConv = attnKConv,
      attnVConv = attnVConv,
      attnPostConv = attnPostConv,
      ffnPostConv = ffnPostConv,
      ffnResQuery = ffnResQuery,
      ffnNorm = ffnNorm,
      ffnGateInp = ffnGateInp,
      nExpertUsed = used,
      nFfExp = ffExp,
      expertWeightsScale = scale,
      expProbsB = expProbsB,
      ffnGateUpExps = gateUpExps,
      ffnDownExps = downExps,
      attnNorm = attnNorm,
      attnQInpNorm = attnQInpNorm,
      attnKInpNorm = attnKInpNorm,
      attnVInpNorm = attnVInpNorm,
      attnKConvProj = attnKConvProj,
      attnVConvProj = attnVConvProj,
      attnResQuery = attnResQuery,
    )

  /** The loop weights of core layer `il`: the message query, and the gates of its four
    * controllers in the order q, k, v, ffn.
    */
  private def loopLayer(gguf: GgufFile, c: Inkling2Config, il: Int): Either[String, Inkling2LoopLayer] =
    import c.*
    val prefix = s"blk.$il."
    for
      msgQuery <- matrix(gguf, prefix + "loop_msg_query.weight", 4, nEmbd)
      down      <- controllers(gguf, prefix, "ctrl_down", gateRank, 2 * nEmbd)
      gain      <- controllers(gguf, prefix, "ctrl_gain", nEmbd, gateRank)
      forget    <- controllers(gguf, prefix, "ctrl_forget", nEmbd, gateRank)
    yield Inkling2LoopLayer(
      msgQuery = msgQuery,
      ctrlDown = down,
      ctrlGain = gain,
      ctrlForget = forget,
    )

  /** The weights of one kind of gate for all four controllers of a core layer. The
    * controllers are query, key, value and feed-forward, in that order.
    */
  private def controllers(gguf: GgufFile, prefix: String, gate: String, rows: Int, cols: Int): Either[String, Array[Array[Float]]] =
    for
      q   <- matrix(gguf, prefix + s"loop_q_$gate.weight", rows, cols)
      k   <- matrix(gguf, prefix + s"loop_k_$gate.weight", rows, cols)
      v   <- matrix(gguf, prefix + s"loop_v_$gate.weight", rows, cols)
      ffn <- matrix(gguf, prefix + s"loop_ffn_$gate.weight", rows, cols)
    yield Array(q, k, v, ffn)

  /** Loads a tensor that must be present and must have shape `dims` (outermost first),
    * decoded to floats in ggml memory order.
    */
  private def matrix(gguf: GgufFile, name: String, dims: Int*): Either[String, Array[Float]] =
    for
      tensor <- gguf.tensorOpt(name).toRight(s"tensor $name is not in the file")
      shaped <- checked(tensor, name, dims)
    yield Dequant.all(shaped)

  /** A tensor that the family leaves to its layers, and that a file may leave out. */
  private def optional(gguf: GgufFile, name: String, dims: Int*): Either[String, Option[Array[Float]]] =
    gguf.tensorOpt(name) match
      case None    => Right(None)
      case Some(t) => for ok <- checked(t, name, dims) yield Some(Dequant.all(ok))

  /** A tensor that belongs to the layer only when `present`. A layer that needs it and a
    * file that withholds it is a broken file.
    */
  private def maybe(gguf: GgufFile, name: String, present: Boolean, dims: Int*): Either[String, Option[Array[Float]]] =
    if !present then Right(None) else for weights <- matrix(gguf, name, dims*) yield Some(weights)

  /** Checks that the tensor has the shape the family gives it. */
  private def checked(t: TensorInfo, name: String, dims: Seq[Int]): Either[String, TensorInfo] =
    Either.cond(
      t.shape.sameElements(dims),
      t,
      s"tensor $name has shape ${t.shape.mkString("[", ", ", "]")}, expected ${dims.mkString("[", ", ", "]")}",
    )
