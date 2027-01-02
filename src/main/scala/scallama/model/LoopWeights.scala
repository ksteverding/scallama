package scallama.model

import scallama.Sizes
import scallama.backend.{Backend, LogScale, LoopGate, LoopQkv, RelativeHeads, WeightLoader}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.model.inkling2.Inkling2Config
import java.lang.foreign.Arena

/** The weights of a looped model (Inkling 2) on a backend. Each layer's weights are stored
  * once, however many passes run that layer. The weights also include what a layer of the
  * loop has for the passes after the first, and what comes before the first layer and after
  * the last. The matrices are placed as the file has them. Gains, queries, factors and taps
  * are few, and the operations of the loop read them as floats.
  */
private[model] final class LoopWeights[B <: Backend & Singleton](val backend: B, gguf: GgufFile, val shape: Inkling2Config):
  import backend.Weight
  import shape.{headDim, nConv, nEmbd, nExpert, nHead, nHeadKv, nRelative}
  require(backend.loopOps.isDefined, s"${backend.name} has no operations for a looped model")
  val kvDim: Int = Sizes.elements(nHeadKv, headDim)
  val qDim: Int  = Sizes.elements(nHead, headDim)

  private val load = WeightLoader[backend.type](backend, gguf)
  private def matrix(name: String, rows: Int, cols: Int): Weight = load.matrix(name, rows, cols)
  private def floats(name: String, rows: Int, cols: Int): Weight = load.floats(name, rows, cols)

  /** What a layer of the loop has for the passes after the first: the queries that read what
    * the pass before left, one for each of the layer's four inputs (queries, keys, values and
    * the experts' input), and a gate for each.
    */
  final case class Listening(queries: Weight, gates: IndexedSeq[LoopGate[Weight]])

  final class Layer(i: Int):
    private def named(name: String) = s"blk.$i.$name.weight"
    /** Whether the layer reads a window of its sequence, and not all of it. */
    val windowed: Boolean = shape.isSwa(i)
    /** The queries that mix the layer's inputs from the saved blocks. A layer with a window
      * has one query. A layer without a window has one for each input. The first layer has none.
      */
    val inputQueries: Option[Weight] = Option.when(i > 0)(floats(named("attn_res_query"), if windowed then 1 else 3, nEmbd))
    /** The gains of the norms of the three inputs: one for all three in a layer with a window. */
    val inputGains: IndexedSeq[Weight] =
      if windowed then IndexedSeq(floats(named("attn_norm"), 1, nEmbd))
      else IndexedSeq("q", "k", "v").map(of => floats(named(s"attn_${of}_inp_norm"), 1, nEmbd))
    val (q, k, v)         = (matrix(named("attn_q"), qDim, nEmbd), matrix(named("attn_k"), kvDim, nEmbd), matrix(named("attn_v"), kvDim, nEmbd))
    val (relative, sinks) = (matrix(named("attn_rel"), nHead * nRelative, nEmbd), matrix(named("attn_sink_proj"), nHead, nEmbd))
    val (gate, out)       = (matrix(named("attn_gate"), qDim, nEmbd), matrix(named("attn_output"), nEmbd, qDim))
    /** The projections to the taps a row makes for its keys and for its values, in a layer without a window. */
    val keyTaps: Option[Weight]   = Option.unless(windowed)(matrix(named("attn_k_conv_proj"), nHeadKv * nConv, nEmbd))
    val valueTaps: Option[Weight] = Option.unless(windowed)(matrix(named("attn_v_conv_proj"), nHeadKv * nConv, nEmbd))
    val (qClip, relativeClip)     = (floats(named("attn_q_clip"), nHead, headDim), floats(named("attn_rel_clip"), nHead, nRelative))
    /** A layer with a window has weights for the distances inside it. A layer without one has
      * weights for the model's extent, and its scores grow with the position.
      */
    val heads: RelativeHeads =
      if windowed then RelativeHeads(nHead, nHeadKv, headDim, nRelative, shape.slidingWindow, shape.slidingWindow, None)
      else RelativeHeads(nHead, nHeadKv, headDim, nRelative, shape.nRelativeExtent, Int.MaxValue, Some(LogScale(shape.logScaleFloor, shape.logScaleAlpha)))
    val bias: Weight      = floats(named("attn_rel_bias"), heads.extent, nRelative)
    val (kConv, vConv)    = (floats(named("attn_k_conv"), kvDim, nConv), floats(named("attn_v_conv"), kvDim, nConv))
    val qkv: LoopQkv[Weight] = LoopQkv(nHead, nHeadKv, headDim, nRelative, nConv, qClip, relativeClip, shape.qkClip, shape.relativeClip, kConv, vConv, shape.rmsEps)
    val (afterAttention, afterExperts) = (floats(named("attn_post_conv"), nEmbd, nConv), floats(named("ffn_post_conv"), nEmbd, nConv))
    val (ffnQuery, ffnGain)            = (floats(named("ffn_res_query"), 1, nEmbd), floats(named("ffn_norm"), 1, nEmbd))
    val router: Weight    = matrix(named("ffn_gate_inp"), nExpert, nEmbd)
    val used: Int         = shape.nExpertUsed(i)
    /** Gate and up in one tensor, as Gemma 4 has them. The file's bias is added to a
      * row's routing weights when it chooses its experts, and not when it weighs them.
      */
    val experts: backend.Experts =
      val (gateUp, down) = (gguf.tensor(named("ffn_gate_up_exps")), gguf.tensor(named("ffn_down_exps")))
      val hidden         = shape.nFfExp(i)
      require(gateUp.shape.sameElements(Seq(nExpert, 2 * hidden, nEmbd)) && down.shape.sameElements(Seq(nExpert, nEmbd, hidden)), s"unexpected shapes of $gateUp and $down")
      // Even without a bias, Inkling ranks rounded sigmoid routing weights. Distinct logits can tie.
      val name = s"blk.$i.exp_probs_b.bias"
      val choice = gguf.tensorOpt(name).getOrElse(TensorInfo(name, IArray(nExpert), GgmlType.F32, Arena.ofAuto().allocate(nExpert * 4L, 4)))
      require(choice.elems == nExpert && choice.tpe == GgmlType.F32, s"$name is not a float32 for each of $nExpert experts")
      require(Dequant.all(choice).forall(_.isFinite), s"$name contains a non-finite routing correction")
      backend.fusedExperts(gateUp, down, used, None, Some(choice))
    val listening: Option[Listening] = Option.when(i >= shape.coreStart && i < shape.coreEnd) {
      def gate(of: String) = LoopGate(floats(named(s"loop_${of}_ctrl_down"), shape.gateRank, 2 * nEmbd), floats(named(s"loop_${of}_ctrl_gain"), nEmbd, shape.gateRank),
        floats(named(s"loop_${of}_ctrl_forget"), nEmbd, shape.gateRank))
      Listening(floats(named("loop_msg_query"), 4, nEmbd), IndexedSeq("q", "k", "v", "ffn").map(gate))
    }

  val layers: IArray[Layer] = IArray.tabulate(shape.nLayer)(Layer(_))
  /** The gain of the embeddings' norm, and the query that mixes the last state with the saved
    * blocks before the output.
    */
  val (embeddingGain, outputQuery) = (floats("token_embd_norm.weight", 1, nEmbd), floats("output_res_query.weight", 1, nEmbd))
  /** A gain of ones for the heads of values, which are normalized without one. */
  val unitHead: Weight = load.ones(headDim)

private[model] object LoopWeights:
  /** A table with one row per token, read as its first `rows` rows. A looped model's file
    * pads its vocabulary, and the rows after the last token name nothing.
    */
  def firstRows(table: TensorInfo, rows: Int): TensorInfo =
    require(table.shape.length == 2 && table.rows >= rows, s"${table.name} is ${table.shape.mkString("[", "×", "]")}, where the model has $rows tokens")
    require(table.factors.isEmpty || table.rows == rows, s"${table.name} has factors for more rows than the model has tokens")
    if table.rows == rows then table else table.copy(shape = IArray(rows, table.cols), data = table.data.asSlice(0, rows * table.tpe.byteSize(table.cols)))
