package scallama.model

import scallama.loop
import scallama.backend.{Backend, DeltaShape, ExpertBias, Hadamard, RopePairing}
import scallama.gguf.{Dequant, Factors, GgmlType, GgufFile, TensorInfo}
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}

/** The parameters of a model on a backend, grouped by what they are for. A model family adds
  * parts to the common decoder: norms after each sub-block, a layer output scale, values
  * taken from the key projection, biases, a gate on the output of attention, experts,
  * and layers of linear attention or convolution. The file's tensors decide which parts are used.
  */
private[model] final class Weights[B <: Backend & Singleton](val backend: B, gguf: GgufFile, config: ModelConfig, val first: Int = 0, end: Option[Int] = None, positions: Int = 0, offset: Int = 0):
  import backend.Weight
  import config.*
  require(!architecture.denseFirst || backend.supportsExpertRouting(expertRouting),
    s"${backend.name} has no kernels for ${architecture.id}'s expert routing yet: the processor's backend runs it")

  require(nemo.isEmpty || backend.nemoOps.isDefined, s"${backend.name} does not implement NemoChonk")

  /** The feed-forward block of a layer. */
  sealed trait FeedForward
  /** @param hidden the width inside the block, which may differ from layer to layer */
  final case class Dense(gate: Weight, up: Weight, down: Weight, hidden: Int) extends FeedForward
  /** @param shared an expert that every row also goes through, added to the routed experts' sum */
  final case class Routed(router: Weight, experts: backend.Experts, shared: Option[Shared] = None) extends FeedForward
  /** @param share a weight row whose product with the block's input passes through a sigmoid
    *              and sets how much of the expert counts (Qwen3.5). Without it, all of the
    *              expert's output counts (Flint).
    */
  final case class Shared(expert: Dense, share: Option[Weight])
  /** A dense block and routed experts side by side, as in Gemma 4 26B. Each reads the layer's
    * state through its own normalization. The dense block uses the layer's `ffnNorm`. Each
    * output is normalized (`denseAfter`, `routedAfter`), and the block outputs the sum of the
    * two. The router reads the same input as the experts, including the gains on that input.
    */
  final case class Beside(dense: Dense, denseAfter: Weight, routed: Routed, routedBefore: Weight, routedAfter: Weight) extends FeedForward

  /** What lets the tokens of a sequence see each other in a layer. */
  sealed trait Mixer

  /** Attention over the cached keys and values of the sequence.
    *
    * @param v        where there is no value projection, the key projection provides the values too
    * @param biases   the biases of the query, key and value projections, in families that have them
    * @param gated    whether the query projection also outputs a gate for each head's attention
    *                 output. The query projection then has twice as many rows.
    * @param headGate a projection to one number per head (LFM3) or per attention output (Muse
    *                 Glimmer). The sigmoid of its output multiplies the attention output.
    * @param gateRows how many numbers per row that projection has
    */
  final case class Attention(
      shape: AttentionShape,
      q: Weight,
      k: Weight,
      v: Option[Weight],
      biases: Seq[Option[Weight]],
      qNorm: Option[Weight],
      kNorm: Option[Weight],
      o: Weight,
      outputBias: Option[Weight],
      sinks: Option[Weight],
      gated: Boolean,
      headGate: Option[Weight],
      frequencies: Array[Double],
      pairing: RopePairing,
      indexer: Option[Indexer] = None,
      gateRows: Int = 0,
  ) extends Mixer

  /** Chooses which blocks a layer of attention reads (see `Indexing`). It holds the projections
    * of the layer's input to a raw key and to the indexer's queries, and the gains of their
    * normalizations. It also holds the layer's number among the layers of attention.
    */
  final case class Indexer(key: Weight, query: Weight, keyGain: Weight, queryGain: Weight, slot: Int)

  /** Attention where this layer's queries read the keys and values that layer `from` cached. */
  final case class Borrowing(shape: AttentionShape, q: Weight, qNorm: Option[Weight], o: Weight, frequencies: Array[Double], pairing: RopePairing, from: Int) extends Mixer

  /** The layer's own input (see [[PerLayerInputs]]): a gate that sets how much of the input
    * passes into the stream, the projection back to the model's width, and the gain of the
    * normalization after that projection.
    */
  final case class OwnInput(gate: Weight, projection: Weight, norm: Weight)

  /** Gives every layer an input of its own for each row: a projection of the row's embedding,
    * with the gain of the normalization after that projection, and, in models that generate, a
    * second table of token embeddings on the host. The projection and the table each have the
    * width of all the layers' inputs side by side.
    */
  final case class PerLayerInputs(byToken: Option[TensorInfo], projection: Weight, norm: Weight)

  /** The short convolution of LFM (see `Backend.shortConv`).
    *
    * @param slot which memory this layer uses for the sequence
    * @param in   the projection to the three vectors that make up the convolution
    */
  final case class ShortConv(slot: Int, in: Weight, taps: Weight, out: Weight) extends Mixer

  /** Linear attention by the gated delta rule (see `Backend.deltaNet`).
    *
    * @param slot  which memory this layer uses for the sequence
    * @param mixed the projection to queries, keys and values side by side
    */
  final case class Linear(slot: Int, mixed: Weight, gate: Weight, beta: Weight, alpha: Weight, out: Weight, rule: backend.DeltaWeights,
      shape: DeltaShape, grouped: Boolean) extends Mixer

  /** The names of weights that some files store in a turned basis (see [[Turned]]). */
  private val turnedNames: Set[String] = gguf.get[IArray[String]]("prism.hadamard.weight_names").fold(Set.empty)(_.toSet)
  require(turnedNames.isEmpty || gguf.get[Int]("prism.hadamard.block_size").isDefined, "turned weights require a Hadamard block_size")
  private val turnedWeights            = scala.collection.mutable.Map.empty[String, Weight]
  val groupedValues: Option[DeltaShape] = GroupedValues.permutation(gguf, delta)

  /** The weight of a tensor, recorded as turned when the file lists it as turned. */
  private def placed(t: TensorInfo, turned: Boolean): Weight =
    val w = backend.weight(t)
    if turned then turnedWeights(t.name) = w
    w

  private def matrix(t: TensorInfo): Weight = placed(t, turnedNames(t.name))

  private def requirePlain(name: String): Unit = require(!turnedNames(name), s"a turned input basis is unsupported for $name")

  /** Matrix placement and host row lookup use the stored row count and stride. */
  private def requireShape(t: TensorInfo, rows: Int, cols: Int, what: String): Unit =
    require(t.rows == rows && t.cols == cols && t.elems == rows.toLong * cols,
      s"${t.name} is ${t.shape.mkString("[", "×", "]")}, where $what is [$rows×$cols]")

  /** The loader reads a tensor as one vector of `elems` values, whatever its shape. It reads
    * the elements in the order the file stores them. A final norm may be stored as a vector,
    * a row, or any other shape that has the model's width.
    */
  private def requireElements(t: TensorInfo, elems: Int, what: String): Unit =
    require(t.elems == elems,
      s"${t.name} is ${t.shape.mkString("[", "×", "]")} with ${t.elems} elements, where $what has $elems values")

  // The tensors are read once, for validation and for placement, so validation and placement
  // cannot disagree about which tensor they mean. Before any weight is placed, validation checks
  // that the embedding and output have `vocabSize` rows and that the final norm has `dim` values.
  private val projectsOut      = architecture == Architecture.GemmaEmbedding2
  // Kev also evaluates vocabulary logits for the shared prefix of its questions.
  private val readsOutput = decision.fold(causal && pooling.isEmpty)(d => d.kind != DecisionKind.Lfm2D1Omni && d.kind != DecisionKind.Clef)
  // A looped model's file pads its vocabulary, so the code reads only the rows for its tokens.
  private def table(name: String) = gguf.tensorOpt(name).map(t => if looping.isDefined then LoopWeights.firstRows(t, vocabSize) else t)
  val embedding: TensorInfo    = table("token_embd.weight").getOrElse(gguf.tensor("token_embd.weight"))
  // A model with several streams joins them before the output and has no norm at the output.
  private val outputNormTensor = Option.when(config.streams.isEmpty)(gguf.tensorOpt("output_norm.weight").getOrElse(gguf.tensor("token_embd_norm.weight")))
  private val outputTensor     = table("output.weight")
  private val projectionTensor = if projectsOut then outputTensor else gguf.tensorOpt("cls.output.weight")
  private val projectionBias   = gguf.tensorOpt("cls.output.bias").filterNot(_ => projectsOut)

  lazy val projectionWidth: Int =
    val width = config.projected.getOrElse(dim)
    projectionTensor match
      case Some(t) =>
        requireShape(t, width, dim, "the final-state projection")
        projectionBias.foreach(requireElements(_, width, "the projection bias"))
      case None =>
        require(!projectsOut, "gemma-embedding2 has no output.weight to project its states")
        require(width == dim, s"a projection from $dim to $width needs cls.output.weight")
    width

  private val ignored = IgnoredTensors(gguf, architecture.id)
  import ignored.unused

  private def validateShapes(): Unit =
    requireShape(embedding, vocabSize, dim, "the model's vocabulary and width")
    for t <- outputNormTensor do { requireElements(t, dim, "the model's width"); unused(t.name.stripSuffix("weight") + "bias") }
    if readsOutput || projectsOut then unused("output.bias")
    if !projectsOut && readsOutput then outputTensor.foreach(t => requireShape(t, vocabSize, dim, "the model's vocabulary and width"))
    if projectsOut || (pooling.isDefined && (projected.isDefined || (decision.isEmpty && headLayers == 0))) then { val _ = projectionWidth }
    if decision.exists(_.kind == DecisionKind.Clef) then
      turnedNames.filter(n => n.startsWith("dec.") || n.startsWith("decision.")).foreach(requirePlain)
      requirePlain("token_types.weight")
      requirePlain(outputTensor.getOrElse(embedding).name)
  validateShapes()
  // Gemma 4's expert pass takes two factors as they are stored (`fusedRouted`).
  Factors.requireRead(gguf)(t => architecture == Architecture.Gemma4 && (t.name.endsWith(".ffn_down_exps.scale") || t.name.endsWith(".ffn_gate_inp.scale")))

  final class Layer(i: Int):
    private val number = offset + i
    private def tensor(name: String): TensorInfo       = gguf.tensor(s"blk.$number.$name.weight")
    private def weight(name: String): Weight           = backend.weight(tensor(name))
    private def optional(name: String): Option[Weight] = gguf.tensorOpt(s"blk.$number.$name.weight").map(backend.weight)
    private def matrix(name: String, rows: Int, cols: Int, canTurn: Boolean = true): Weight =
      val t = tensor(name)
      requireShape(t, rows, cols, s"layer $number")
      placed(t, canTurn && turnedNames(t.name))
    private def gain(t: TensorInfo, width: Int): Weight =
      requireElements(t, width, "the normalized row")
      unused(t.name.stripSuffix("weight") + "bias")
      backend.weight(t)
    private def optionalGain(name: String, width: Int): Option[Weight] = gguf.tensorOpt(s"blk.$number.$name.weight").map(gain(_, width))
    private def checked(t: TensorInfo, shape: Seq[Int]): Weight =
      require(t.shape.sameElements(shape), s"unexpected shape of $t")
      backend.weight(t)

    private def bias(name: String, shape: Int*): Option[Weight] =
      val key = s"blk.$number.$name.bias"
      val info = if architecture == Architecture.GptOss then Some(gguf.tensor(key)) else gguf.tensorOpt(key)
      info.map(checked(_, shape))
    /** Finds a tensor whose name appears with or without a suffix. */
    private def either(names: String*): Weight =
      backend.weight(names.flatMap(name => gguf.tensorOpt(s"blk.$number.$name")).headOption.getOrElse(throw IllegalArgumentException(s"none of ${names.mkString(", ")} in layer $number")))

    /** The gain of the normalization before the first sub-block. A model with several streams
      * has its mixer at that point instead (`StreamWeights`).
      */
    val attnNorm: Option[Weight] = Option.when(streams.isEmpty)(gain(tensor("attn_norm"), dim))

    val mixer: Mixer =
      if recurrent(i) && delta.isEmpty then
        ShortConv(recurrent.take(i).count(identity), matrix("shortconv.in_proj", 3 * dim, dim),
          matrix("shortconv.conv", dim, conv.getOrElse(0), canTurn = false), matrix("shortconv.out_proj", dim, dim, canTurn = false))
      else if recurrent(i) then
        val shape = delta.getOrElse(throw IllegalArgumentException("a layer of linear attention without its sizes"))
        val rule  = backend.DeltaWeights(weight("ssm_conv1d"), either("ssm_dt.bias", "ssm_dt"), either("ssm_a", "ssm_a.weight"), weight("ssm_norm"))
        Linear(recurrent.take(i).count(identity), matrix("attn_qkv", shape.mixedDim, dim), matrix("attn_gate", shape.valueDim, dim),
          matrix("ssm_beta", shape.valueHeads, dim), matrix("ssm_alpha", shape.valueHeads, dim), matrix("ssm_out", dim, shape.valueDim), rule,
          shape, groupedValues.isDefined && turnedNames(s"blk.$number.ssm_out.weight"))
      else if attention(i).borrowed.isDefined then
        val shape = attention(i)
        val queries = heads * shape.headDim
        for name <- Seq("attn_q", "attn_output") do unused(s"blk.$number.$name.bias")
        Borrowing(shape, matrix("attn_q", queries, dim), optionalGain("attn_q_norm", shape.headDim), matrix("attn_output", dim, queries),
          rotary(shape), architecture.ropePairing, shape.borrowed.getOrElse(i))
      else
        val shape = attention(i)
        val queries = heads * shape.headDim
        val keys = shape.kvHeads * shape.headDim
        for name <- Seq("attn_v_norm.weight", "attn_qkv.bias") do unused(s"blk.$number.$name")
        if architecture.denseFirst then Seq("attn_q_norm", "attn_k_norm").foreach(name => unused(s"blk.$number.$name.bias"))
        val gated = tensor("attn_q").rows == 2L * queries
        val gate = gguf.tensorOpt(s"blk.$number.attn_gate.weight")
        gate.foreach(AttentionGate.check(_, heads, queries, dim))
        val globalTie = architecture.normalizesValues && shape.window == ModelConfig.Unlimited &&
          (architecture == Architecture.GemmaEmbedding2 || perLayerInput.isEmpty)
        val tied = globalTie && gguf.tensorOpt(s"blk.$number.attn_v.weight").isEmpty
        Attention(
          shape = shape,
          q = matrix("attn_q", if gated then 2 * queries else queries, dim),
          k = matrix("attn_k", keys, dim),
          v = Option.unless(tied)(matrix("attn_v", keys, dim)),
          biases = Seq(bias("attn_q", heads * shape.headDim), bias("attn_k", shape.kvHeads * shape.headDim), bias("attn_v", shape.kvHeads * shape.headDim)),
          qNorm = if architecture.denseFirst then Some(checked(tensor("attn_q_norm"), Seq(shape.headDim))) else optionalGain("attn_q_norm", shape.headDim),
          kNorm = if architecture.denseFirst then Some(checked(tensor("attn_k_norm"), Seq(shape.headDim))) else optionalGain("attn_k_norm", shape.headDim),
          o = matrix("attn_output", dim, queries),
          outputBias = bias("attn_output", dim),
          sinks = Option.when(architecture == Architecture.GptOss || architecture == Architecture.Flint) {
            checked(tensor("attn_sinks"), Seq(heads))
          },
          gated = gated,
          headGate = gate.map(t => matrix("attn_gate", t.rows, dim)),
          frequencies = rotary(shape),
          pairing = shape.rotated.fold(architecture.ropePairing)(RopePairing.SplitFront(_)),
          indexer = config.indexer.filter(_ => gguf.tensorOpt(s"blk.$number.indexer.k_proj.weight").isDefined).map { ix =>
            Indexer(matrix("indexer.k_proj", ix.headDim, dim), matrix("indexer.q_proj", ix.heads * ix.headDim, dim), optional("indexer.k_norm").get,
              optional("indexer.q_norm").get, config.recurrent.take(i).count(!_))
          },
          gateRows = gate.fold(0)(_.rows),
        )

    // Qwen3.5 gives the normalization before its feed-forward block the name that Gemma gives
    // the normalization after attention.
    private val normsBeforeFeedForward = architecture.likeQwen35 || architecture == Architecture.GptOss
    val attnPostNorm: Option[Weight]   = if normsBeforeFeedForward || streams.isDefined then None else optionalGain("post_attention_norm", dim)
    if normsBeforeFeedForward then unused(s"blk.$number.ffn_norm.weight")
    val ffnNorm: Option[Weight] = Option.when(streams.isEmpty)(gain(tensor(if normsBeforeFeedForward then "post_attention_norm" else "ffn_norm"), dim))
    private def dense(): Dense =
      for name <- Seq("ffn_gate", "ffn_up", "ffn_down") do unused(s"blk.$number.$name.bias")
      val hidden = tensor("ffn_gate").rows
      require(hidden > 0 && hidden <= ffnDim, s"blk.$number.ffn_gate.weight has $hidden rows for a feed-forward workspace of $ffnDim")
      Dense(matrix("ffn_gate", hidden, dim), matrix("ffn_up", hidden, dim), matrix("ffn_down", dim, hidden), hidden)

    /** Gemma 4's experts: gate and up are in one tensor, and the down matrix has one factor per
      * expert for what it puts out. Their router reads `rms(x) / √dim · s` (`ffn_gate_inp.scale`),
      * and the experts read `rms(x) · g` (`before`). The router receives the experts' input, and
      * its columns are scaled by `s / (√dim · g)`. The products are the same, and the router does
      * not need an input of its own.
      */
    private def fusedRouted(router: TensorInfo, before: TensorInfo): Routed =
      val shape  = experts.getOrElse(throw IllegalArgumentException("the file has expert tensors but no expert counts"))
      val gateUp = tensor("ffn_gate_up_exps")
      val down   = tensor("ffn_down_exps")
      require(gateUp.shape.sameElements(Seq(shape.count, 2 * shape.hidden, dim)) && down.shape.sameElements(Seq(shape.count, dim, shape.hidden)) &&
        router.shape.sameElements(Seq(shape.count, dim)), s"unexpected shapes of $router, $gateUp and $down")
      Seq(router.name, gateUp.name, down.name).foreach(requirePlain)
      val scales = gguf.tensorOpt(s"blk.$number.ffn_down_exps.scale").map { t =>
        requireElements(t, shape.count, "the scales of the experts' down matrices")
        IArray.unsafeFromArray(Dequant.all(t))
      }
      val inputScale = gguf.tensor(s"blk.$number.ffn_gate_inp.scale")
      Seq(inputScale, before).foreach(requireElements(_, dim, "the model's width"))
      val (s, g) = (Dequant.all(inputScale), Dequant.all(before))
      require(g.forall(v => v != 0f && v.isFinite), s"${before.name} has a gain of zero, which the router cannot be given")
      val columns = Array.tabulate(dim)(c => s(c) / (Math.sqrt(dim) * g(c)))
      require(columns.forall(_.toFloat.isFinite), s"${inputScale.name} over ${before.name} gives the router a factor that a float cannot hold")
      val folded  = Dequant.all(router)
      loop(folded.length)(i => folded(i) = (folded(i) * columns(i % dim)).toFloat)
      require(folded.forall(_.isFinite), s"${router.name} with the factors of ${inputScale.name} over ${before.name} is not finite")
      val data = Arena.ofAuto().allocate(folded.length * 4L, 4)
      MemorySegment.copy(folded, 0, data, ValueLayout.JAVA_FLOAT, 0, folded.length)
      Routed(backend.weight(TensorInfo(router.name, IArray(shape.count, dim), GgmlType.F32, data)), backend.fusedExperts(gateUp, down, shape.used, scales))

    /** Flint 1.1: the leading layers have dense blocks of the file's feed-forward width, and
      * the layers after them have routed experts together with one shared expert. The loader
      * reads and validates the header's `expert_shared_count`. The reference graph uses one
      * shared-expert tensor set of `expert_shared_feed_forward_length`.
      */
    private def flintFfn: FeedForward =
      val routerKey = s"blk.$number.ffn_gate_inp.weight"
      if number < leadingDense then
        require(gguf.tensorOpt(routerKey).isEmpty, s"$routerKey is present in leading dense layer $number")
        val gate = tensor("ffn_gate")
        require(gate.rows == ffnDim, s"${gate.name} is ${gate.shape.mkString("[", "×", "]")}, where leading dense layer $number needs width $ffnDim")
        dense()
      else
        unused(s"blk.$number.exp_probs_b.bias")
        require(gguf.tensorOpt(s"blk.$number.ffn_exp_probs_b.bias").isEmpty,
          s"blk.$number.ffn_exp_probs_b.bias is present, and flint's optional router selection bias is unsupported")
        val shape = experts.getOrElse(throw IllegalArgumentException("the file has expert tensors but no expert counts"))
        val router = gguf.tensor(routerKey)
        val gate  = tensor("ffn_gate_exps")
        val up    = tensor("ffn_up_exps")
        val down  = tensor("ffn_down_exps")
        require(gate.shape.sameElements(Seq(shape.count, shape.hidden, dim)), s"unexpected shape of $gate")
        require(up.shape.sameElements(Seq(shape.count, shape.hidden, dim)), s"unexpected shape of $up")
        require(down.shape.sameElements(Seq(shape.count, dim, shape.hidden)), s"unexpected shape of $down")
        require(router.shape.sameElements(Seq(shape.count, dim)), s"unexpected shape of $router")
        Seq(router.name, gate.name, up.name, down.name).foreach(requirePlain)
        val shared = sharedExpertWidth.getOrElse(throw IllegalArgumentException("flint has no shared expert width"))
        require(shared <= ffnDim, s"flint.expert_shared_feed_forward_length is $shared, wider than the feed-forward workspace of $ffnDim")
        val sharedGate = tensor("ffn_gate_shexp")
        val sharedUp   = tensor("ffn_up_shexp")
        val sharedDown = tensor("ffn_down_shexp")
        require(sharedGate.shape.sameElements(Seq(shared, dim)), s"unexpected shape of $sharedGate")
        require(sharedUp.shape.sameElements(Seq(shared, dim)), s"unexpected shape of $sharedUp")
        require(sharedDown.shape.sameElements(Seq(dim, shared)), s"unexpected shape of $sharedDown")
        val routing = checked(router, Seq(shape.count, dim))
        val set = backend.experts(gate, up, down, shape.used)
        Routed(routing, set, Some(sharedExpert(shared)))

    /** The shared expert with `width` hidden units that every row also goes through, in addition
      * to the routed experts.
      */
    private def sharedExpert(width: Int): Shared =
      val share = gguf.tensorOpt(s"blk.$number.ffn_gate_inp_shexp.weight").map { t =>
        requireElements(t, dim, "the model's width")
        backend.weight(t.asRow)
      }
      Shared(Dense(matrix("ffn_gate_shexp", width, dim), matrix("ffn_up_shexp", width, dim), matrix("ffn_down_shexp", dim, width), width), share)

    val ffn: FeedForward = if architecture == Architecture.Flint then flintFfn else gguf.tensorOpt(s"blk.$number.ffn_gate_inp.weight") match
      case None => dense()
      case Some(router) if gguf.tensorOpt(s"blk.$number.ffn_gate_up_exps.weight").isDefined =>
        val before = tensor("pre_ffw_norm_2")
        Beside(dense(), gain(tensor("post_ffw_norm_1"), dim), fusedRouted(router, before), backend.weight(before), gain(tensor("post_ffw_norm_2"), dim))
      case Some(router) =>
        val shape = experts.getOrElse(throw IllegalArgumentException("the file has expert tensors but no expert counts"))
        val gate  = tensor("ffn_gate_exps")
        require(gate.shape.sameElements(Seq(shape.count, shape.hidden, dim)), s"unexpected shape of $gate")
        val up = tensor("ffn_up_exps")
        val down = tensor("ffn_down_exps")
        Seq(router.name, gate.name, up.name, down.name).foreach(requirePlain)
        val routing = checked(router, Seq(shape.count, dim))
        val set = if architecture == Architecture.GptOss then
          def offset(name: String, dims: Int*) =
            val t = gguf.tensor(s"blk.$number.$name.bias")
            require(t.shape.sameElements(dims), s"unexpected shape of $t")
            t
          val offsets = ExpertBias(offset("ffn_gate_inp", shape.count), offset("ffn_gate_exps", shape.count, shape.hidden),
            offset("ffn_up_exps", shape.count, shape.hidden), offset("ffn_down_exps", shape.count, dim))
          backend.mappedExperts(gate, up, down, shape.used, offsets)
        else if architecture == Architecture.Lfm2Moe then
          val choice = gguf.tensor(Lfm2MoeConfig.choiceName(number))
          backend.experts(gate, up, down, shape.used, None, Some(choice))
        else backend.experts(gate, up, down, shape.used)
        // The shared expert of a model with several streams is read with the streams (`StreamWeights`).
        require(streams.isDefined || sharedExpertWidth.isDefined || gguf.tensorOpt(s"blk.$number.ffn_up_shexp.weight").isEmpty,
          s"layer $number has a shared expert, and the file does not give its width (${architecture.id}.expert_shared_feed_forward_length)")
        Routed(routing, set, sharedExpertWidth.map(sharedExpert))
    val ffnPostNorm: Option[Weight] = if streams.isDefined then None else optionalGain("post_ffw_norm", dim)
    val ownInput: Option[OwnInput] = perLayerInput.map { width =>
      OwnInput(matrix("inp_gate", width, dim), matrix("proj", dim, width), gain(tensor("post_norm"), dim))
    }
    val outputScale: Option[Float]  = gguf.tensorOpt(s"blk.$number.layer_output_scale.weight").map(Dequant.all(_)(0)).filter(_ != 1f)

    /** The matrices for batch trials. A float router always uses float inputs. */
    def batched: Seq[Weight] =
      val ofMixer = mixer match
        case a: Attention => Seq(a.q, a.k, a.o) ++ a.v
        case s: Borrowing => Seq(s.q, s.o)
        case l: Linear    => Seq(l.mixed, l.gate, l.out)
        case c: ShortConv => Seq(c.in, c.out)
      val ofFeedForward = ffn match
        case Dense(gate, up, down, _) => Seq(gate, up, down)
        case Routed(router, _, shared) =>
          Option.unless(tensor("ffn_gate_inp").tpe == GgmlType.F32)(router).toSeq ++ shared.toSeq.flatMap(s => Seq(s.expert.gate, s.expert.up, s.expert.down))
        // Its router is made F32 at load.
        case Beside(dense, _, _, _, _) => Seq(dense.gate, dense.up, dense.down)
      ofMixer ++ ofFeedForward

  ropeAxes.foreach(backend.prepareRotation)
  private lazy val rotary = RotaryTables(gguf, config, positions)(backend.prepareRotation)

  /** A gain of ones for normalizations that have no gain, when a model family normalizes values. */
  val unitGain: Option[Weight] = Option.when(architecture.normalizesValues) {
    val width = attention.map(_.headDim).max
    val ones  = Arena.ofAuto().allocate(width * 4L, 4)
    loop(width)(i => ones.setAtIndex(ValueLayout.JAVA_FLOAT, i, 1f))
    backend.weight(TensorInfo("unit_gain", IArray(width), GgmlType.F32, ones))
  }

  /** Writes the embedding of `token` to `into` starting at `at`, as the first layer takes it.
    * It reads the row of the table. Where the file stores that row turned, it turns it back.
    * Where the model family scales its embeddings, it scales the row too.
    */
  def embed(token: Int, into: Array[Float], at: Int): Unit =
    Dequant.row(embedding, token, into, at)
    for t <- turned if t.embeddings do
      loop(dim / t.block)(b => Hadamard.turn(into, at + b * t.block, t.block))
      t.hostSigns.get(dim).foreach(signs => loop(dim)(i => into(at + i) *= signs(i)))
    if embeddingScale != 1f then loop(dim)(i => into(at + i) *= embeddingScale)
    if embeddingNorm then EmbeddingNorm(into, at, dim, normEps)

  /** Writes the embeddings of `inputs` into `out`, looked up by the device, and makes each one
    * what `embed` makes of it. Returns false and changes nothing if an input is not a token or
    * if the table's rows are turned.
    */
  def embedded(inputs: Seq[Input], out: backend.Buf): Boolean =
    val plain = turned.forall(!_.embeddings) && inputs.forall(_.isToken)
    if plain then
      backend.lookUp(embedding, inputs.iterator.map(_.fold(identity)((_, _) => 0)).toArray, inputs.length, out)
      if embeddingScale != 1f then backend.scale(out, embeddingScale, inputs.length * dim)
      if embeddingNorm then backend.normalizeRows(out, inputs.length, dim, normEps)
    plain

  /** A block of a decision head: plain attention and a plain feed-forward block. Attention and
    * feed-forward each come after a normalization that subtracts the mean. Every projection and
    * normalization has a bias. One projection produces queries, keys and values side by side.
    */
  final class HeadBlock(i: Int):
    private def weight(name: String): Weight = backend.weight(gguf.tensor(s"blk.$i.$name"))
    private def product(name: String): Weight = matrix(gguf.tensor(s"blk.$i.$name.weight"))
    val (attnNorm, attnNormBias)             = (weight("attn_norm.weight"), weight("attn_norm.bias"))
    val (qkv, qkvBias)                       = (product("attn_qkv"), weight("attn_qkv.bias"))
    val (o, oBias)                           = (product("attn_output"), weight("attn_output.bias"))
    val (ffnNorm, ffnNormBias)               = (weight("ffn_norm.weight"), weight("ffn_norm.bias"))
    val (up, upBias)                         = (product("ffn_up"), weight("ffn_up.bias"))
    val (down, downBias)                     = (product("ffn_down"), weight("ffn_down.bias"))
    val hidden: Int                          = gguf.tensor(s"blk.$i.ffn_up.weight").rows

  /** The decision head of a model that has one: its blocks, one vector for each kind of
    * question, and the scorer that makes one number from a state on the host ([[HeadScorer]]).
    * The vector for the question's kind is added to the model's states before the blocks.
    */
  final class Head:
    val blocks: IArray[HeadBlock] = IArray.tabulate(headLayers)(i => HeadBlock(layers + i))
    val kinds: IndexedSeq[Weight] =
      requirePlain("token_types.weight")
      val table = gguf.tensor("token_types.weight")
      IndexedSeq.tabulate(table.rows)(r => backend.weight(TensorInfo(s"kind_$r", IArray(dim), GgmlType.F32, table.data.asSlice(r * dim * 4L, dim * 4L))))
    private def host(name: String) =
      requirePlain(name)
      Dequant.all(gguf.tensor(name))
    private val scorer = HeadScorer(host, dim, layerNormEps)
    export scorer.score

  val head: Option[Head] = Option.when(headLayers > 0)(Head())

  val perLayer: Option[PerLayerInputs] = perLayerInput.map { width =>
    requirePlain("per_layer_token_embd.weight")
    val byToken = gguf.tensorOpt("per_layer_token_embd.weight")
    val total = layers.toLong * width
    require(total <= Int.MaxValue, s"per-layer input width $total is too large")
    require(architecture != Architecture.Gemma4 || !causal || byToken.isDefined, "Gemma 4 per-layer inputs require per_layer_token_embd.weight")
    byToken.foreach { t =>
      require(t.rows >= vocabSize, s"${t.name} has ${t.rows} rows for $vocabSize tokens")
      requireShape(t, t.rows, total.toInt, "the per-layer token embeddings")
    }
    val projection = gguf.tensor("per_layer_model_proj.weight")
    val norm = gguf.tensor("per_layer_proj_norm.weight")
    requireShape(projection, total.toInt, dim, "the per-layer projection")
    requireElements(norm, width, "the per-layer projection norm")
    PerLayerInputs(byToken, matrix(projection), backend.weight(norm))
  }
  /** A looped model keeps its layers in `looped`, with one copy for all the times each layer runs. */
  val blocks: IArray[Layer] = if looping.isDefined || nemo.isDefined || lightning.isDefined then IArray.empty else IArray.tabulate(end.getOrElse(layers) - first)(i => Layer(first + i))
  ignored.report()
  def batched(from: Int): Seq[Seq[Weight]] =
    lightningWeights.fold(nano.fold(blocks.toSeq.drop(from - first).map(_.batched))(_.layers.toSeq.map(_.batched)))(_.batched)

  val lightningWeights = lightning.map(shape => LightningWeights[backend.type](backend, gguf, config, shape))
  val nano = nemo.map(shape => NemoWeights[backend.type](backend, gguf, config, shape))
  val looped: Option[LoopWeights[backend.type]] = looping.map { shape =>
    require(first == 0 && end.isEmpty, "a looped model is not split between devices")
    LoopWeights[backend.type](backend, gguf, shape)
  }

  /** Whether the rows of a pass can go through all layers the same way, whatever the number of
    * rows (`StablePass.Alike`). A matrix without such a product, such as a float16 one among
    * four-bit ones, makes a row depend on the rows next to it. Experts do the same: the product
    * used for an expert depends on how many rows chose it.
    */
  lazy val multipliedAlike: Boolean = looping.isEmpty && nemo.isEmpty && lightning.isEmpty && blocks.forall { block =>
    block.ffn match
      case _: Dense => block.batched.forall(backend.multipliesAlike)
      case _        => false
  }
  // LFM2 names its last norm `token_embd_norm`, the name of the norm after the embeddings.
  val outNorm: Option[Weight] = outputNormTensor.map(backend.weight)
  val streamed: Option[StreamWeights[backend.type]] = streams.map { shape =>
    require(first == 0 && end.isEmpty, "a model of several streams is not split between devices")
    StreamWeights[backend.type](backend, gguf, config, shape, offset)
  }

  /** The output layer of a Gemma 4 embedding model is not over the vocabulary. */
  // A prediction layer uses the output weights of its target.
  lazy val output: Weight = outputTensor.filterNot(_ => projectsOut) match
    case Some(own) => matrix(own)
    // An embedding table stored turned serves as the output layer as it is.
    case None => placed(embedding, gguf.get[Boolean]("prism.hadamard.tied_output").contains(true))

  /** A projection of the model's final states to another width, with its bias. An embedding
    * model's vectors come from this projection, and so does the input of a decision model's
    * head.
    */
  val projection: Option[(Weight, Option[Weight])] =
    projectionTensor.map(t => (matrix(t), projectionBias.map(backend.weight)))

  /** Set when a file stores its weights in a basis turned by signs and a Hadamard transform,
    * block by block along their input: `W x = W' H (s · x)`. The input to such a weight is
    * turned first. The file names the weights. If the token embeddings are listed as inverse,
    * their rows have to be turned back after they are looked up.
    *
    * @param signs for each input width, the sign of each of its values
    */
  final case class Turned(block: Int, signs: Map[Int, Weight], hostSigns: Map[Int, Array[Float]], weights: Set[Weight], embeddings: Boolean):
    /** The largest input width among the turned weights. */
    def widest: Int = signs.keys.max

  val turned: Option[Turned] = gguf.get[Int]("prism.hadamard.block_size").map { block =>
    require(gguf.get[String]("prism.hadamard.transform").contains("normalized-sylvester-walsh-hadamard"), "an unknown transform of the weights")
    require(gguf.get[String]("prism.hadamard.axis").contains("input-last-dimension") && gguf.get[String]("prism.hadamard.sign_mode").contains("explicit"), "an unknown layout of turned weights")
    // Register the target's output first, including a tied embedding table. This must happen
    // before the names are checked and the set of matrices that need a turn is fixed.
    val ownsOutput = offset == 0 && end.isEmpty
    if ownsOutput then { val _ = output }
    require(turnedWeights.isEmpty || backend.supportsHadamardBlock(block), s"${backend.name} does not support Hadamard blocks of $block")
    val widths = gguf[IArray[Int]]("prism.hadamard.sign_widths")
    val values = gguf[IArray[Int]]("prism.hadamard.sign_values")
    require(widths.nonEmpty && widths.forall(_ > 0) && widths.distinct.length == widths.length, "invalid Hadamard sign_widths")
    require(widths.iterator.map(_.toLong).sum == values.length && values.forall(v => v == -1 || v == 1), "invalid Hadamard sign_values")
    val layerName = """blk\.(\d+)\..+""".r
    for name <- turnedNames do
      val otherSlice = name match
        case layerName(layer) => layer.toIntOption.map(_ - offset).exists(i => i < layers && (i < first || i >= end.getOrElse(layers)))
        case "output.weight" | "token_embd.weight" => !ownsOutput
        case _ => false
      require(turnedWeights.contains(name) || otherSlice, s"unsupported turned weight $name")
      val t = gguf.tensor(name)
      require(gguf.storedTensors.get(name).forall(_.elems == t.elems), s"unsupported turned fused weight $name")
      require(widths.contains(t.cols), s"missing Hadamard signs for $name")
    val byWidth = widths.zip(widths.scanLeft(0)(_ + _)).map((width, from) => width -> Array.tabulate(width)(i => values(from + i).toFloat)).toMap
    val onBackend = byWidth.map { (width, signs) =>
      val data = Arena.ofAuto().allocate(width * 4L, 4)
      loop(width)(i => data.setAtIndex(ValueLayout.JAVA_FLOAT, i, signs(i)))
      width -> backend.weight(TensorInfo(s"signs_$width", IArray(width), GgmlType.F32, data))
    }
    val inverse = gguf.get[IArray[String]]("prism.hadamard.inverse_weight_names").fold(Set.empty[String])(_.toSet)
    require(inverse.subsetOf(Set("token_embd.weight")), s"tables stored turned that are not known: $inverse")
    val tied = gguf.get[Boolean]("prism.hadamard.tied_output").contains(true)
    if outputTensor.isEmpty && readsOutput then require(tied == inverse.nonEmpty, "tied output and inverse token embeddings must use the same basis")
    if inverse.nonEmpty || tied then require(dim % block == 0 && byWidth.contains(dim), s"missing Hadamard blocks or signs for embedding width $dim")
    Turned(block, onBackend, byWidth, turnedWeights.values.toSet, inverse.nonEmpty)
  }
