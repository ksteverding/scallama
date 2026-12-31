package scallama.model.latent

import scallama.backend.CpuBackend
import scallama.backend.CpuBackend.Matrix
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}

private[latent] final case class GlmWeights(embedding: TensorInfo, blocks: IndexedSeq[GlmBlock], norm: Matrix, output: Matrix)

/** The first block has a dense feed-forward network. In later blocks `ffn` is the shared
  * expert, which runs on every row alongside the selected experts.
  */
private[latent] final case class GlmBlock(
    attnNorm: Matrix, attention: GlmAttention, ffnNorm: Matrix, ffn: GlmFfn, routed: Option[GlmExperts])

private[latent] final case class GlmFfn(gate: Matrix, up: Matrix, down: Matrix)

private[latent] final case class GlmExperts(router: Matrix, experts: CpuBackend.ExpertSet)

private[latent] final case class GlmAttention(
    qa: Matrix, qaNorm: Matrix, qb: Matrix, kv: Matrix, kvNorm: Matrix,
    keys: IndexedSeq[Matrix], values: IndexedSeq[Matrix], output: Matrix)

private[latent] object GlmWeights:
  private val matrixTypes = Set(GgmlType.F32, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.Q8_0)

  /** Check the entire directory before the backend allocates space for any product. */
  def validate(file: GgufFile, c: GlmConfig): Unit =
    import c.*
    val names = Set.newBuilder[String]
    def check(name: String, shape: Int*): Unit =
      val t = file.tensorOpt(name).getOrElse(throw IllegalArgumentException(s"missing tensor $name"))
      require(t.shape.sameElements(shape), s"$t must have shape ${shape.mkString("[", "×", "]")}")
      val router = name.endsWith(".ffn_gate_inp.weight")
      if shape.length == 1 || router then
        require(t.tpe == GgmlType.F32, s"$name must be F32, found ${t.tpe}")
      else require(matrixTypes(t.tpe), s"unsupported weight format for $t")
      // A nonfinite score can silently change which experts the router selects.
      if router || name.endsWith(".bias") then
        require(Dequant.all(t).forall(_.isFinite), s"$name contains a nonfinite router weight")
      names += name: Unit

    check("token_embd.weight", vocab, dim)
    check("output_norm.weight", dim)
    check("output.weight", vocab, dim)
    for i <- 0 until layers do
      def weight(name: String, shape: Int*): Unit = check(s"blk.$i.$name.weight", shape*)
      weight("attn_norm", dim)
      weight("attn_q_a", queryRank, dim)
      weight("attn_q_a_norm", queryRank)
      weight("attn_q_b", heads * keyWidth, queryRank)
      weight("attn_kv_a_mqa", rowWidth, dim)
      weight("attn_kv_a_norm", rank)
      weight("attn_k_b", heads, rank, plain)
      weight("attn_v_b", heads, value, rank)
      weight("attn_output", dim, heads * value)
      weight("ffn_norm", dim)
      val suffix = if i == 0 then "" else "_shexp"
      val hidden = if i == 0 then dense else expertWidth
      weight(s"ffn_gate$suffix", hidden, dim)
      weight(s"ffn_up$suffix", hidden, dim)
      weight(s"ffn_down$suffix", dim, hidden)
      if i > 0 then
        weight("ffn_gate_inp", experts, dim)
        check(s"blk.$i.exp_probs_b.bias", experts)
        weight("ffn_gate_exps", experts, expertWidth, dim)
        weight("ffn_up_exps", experts, expertWidth, dim)
        weight("ffn_down_exps", experts, dim, expertWidth)

    val known = names.result()
    for name <- file.tensors.keysIterator do require(known(name), s"unexpected tensor $name")

  /** Load a validated file. Its mapping holds the matrices and the experts for the life of the model. */
  def load(file: GgufFile, c: GlmConfig, cpu: CpuBackend): GlmWeights =
    val blocks = IndexedSeq.tabulate(c.layers)(i => block(file, c, cpu, i))
    GlmWeights(file.tensor("token_embd.weight"), blocks, cpu.weight(file.tensor("output_norm.weight")), cpu.weight(file.tensor("output.weight")))

  private def block(file: GgufFile, c: GlmConfig, cpu: CpuBackend, i: Int): GlmBlock =
    def tensor(name: String): TensorInfo = file.tensor(s"blk.$i.$name.weight")
    def weight(name: String): Matrix = cpu.weight(tensor(name))
    val attention = GlmAttention(
      qa = weight("attn_q_a"),
      qaNorm = weight("attn_q_a_norm"),
      qb = weight("attn_q_b"),
      kv = weight("attn_kv_a_mqa"),
      kvNorm = weight("attn_kv_a_norm"),
      keys = perHead(tensor("attn_k_b"), cpu),
      values = perHead(tensor("attn_v_b"), cpu),
      output = weight("attn_output"),
    )
    val suffix = if i == 0 then "" else "_shexp"
    val ffn = GlmFfn(weight(s"ffn_gate$suffix"), weight(s"ffn_up$suffix"), weight(s"ffn_down$suffix"))
    val routed = Option.when(i > 0) {
      val choice = file.tensor(s"blk.$i.exp_probs_b.bias")
      val experts = cpu.experts(tensor("ffn_gate_exps"), tensor("ffn_up_exps"), tensor("ffn_down_exps"),
        c.used, bias = None, choice = Some(choice))
      GlmExperts(weight("ffn_gate_inp"), experts)
    }
    GlmBlock(weight("attn_norm"), attention, weight("ffn_norm"), ffn, routed)

  /** The GGUF stores each head contiguously, with the key projection already transposed. */
  private def perHead(t: TensorInfo, cpu: CpuBackend): IndexedSeq[Matrix] =
    val shape = t.shape.drop(1)
    val bytes = t.data.byteSize() / t.rows
    IndexedSeq.tabulate(t.rows)(h => cpu.weight(t.copy(shape = shape, data = t.data.asSlice(h * bytes, bytes))))
