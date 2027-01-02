package scallama.model

import scallama.Sizes
import scallama.Top
import scallama.backend.{Activation, Backend, RopePairing, Rotation, Span, WeightLoader}
import scallama.gguf.{Dequant, GgufFile}

/** The Gemma 4 assistant reads the target's KV cache throughout a draft. The only state
  * carried from one proposed token to the next is a vector of the target's width.
  *
  * It drafts for up to `lanes` sequences at once. Sequence `i` uses row `i` of its buffers,
  * has its own state and reads the cache of its own sequence. The weights are read once for
  * all of them, because one step reads the whole assistant, most of it the vocabulary's rows.
  */
private[scallama] final class GemmaAssistant[B <: Backend & Singleton](
    val backend: B, file: GgufFile, target: ModelConfig, config: GemmaAssistantConfig, lanes: Int = 1,
):
  require(lanes >= 1, "an assistant drafts for one sequence at least")
  import backend.{Buf, Weight}
  import config.{dim, heads, normEps}

  private val loader = WeightLoader[backend.type](backend, file)
  private def matrix(name: String): Weight = backend.weight(file.tensor(s"$name.weight"))
  private def gain(name: String): Weight = loader.float32(s"$name.weight")

  private val pre     = matrix("nextn.pre_projection")
  private val post    = matrix("nextn.post_projection")
  private val outNorm = gain("output_norm")
  private val head    = AssistantHead[backend.type](backend, file, config, lanes)

  // Full attention uses proportional RoPE. In GGUF, large divisors in rope_freqs encode the
  // stationary pairs, while the pairing stays split-half across the entire head width.
  private lazy val divisors = config.rotaryDivisors.fold(Dequant.all(file.tensor("rope_freqs.weight")))(_.toArray)
  private val rotations = config.attention.distinct.map { shape =>
    val angles = shape.frequencies(Option.when(shape.ropeFactors)(divisors), target.yarn)
    shape -> Rotation(angles, RopePairing.SplitHalf)
  }.toMap

  private final class Block(i: Int):
    val shape    = config.attention(i)
    val producer = shape.borrowed.getOrElse(throw IllegalArgumentException(s"assistant layer $i has no target KV producer"))
    val rotation = rotations(shape)
    // With anchor p and sliding window w, llama.cpp admits p - key < w. Only keys below p
    // are committed, so this reads [max(0, p - w + 1), p), the last w - 1 KV rows.
    val keys     = if shape.window == ModelConfig.Unlimited then shape.window else shape.window - 1
    private def name(part: String): String = s"blk.$i.$part"
    val attnNorm = gain(name("attn_norm"))
    val query    = matrix(name("attn_q"))
    val qNorm    = Some(gain(name("attn_q_norm")))
    val output   = matrix(name("attn_output"))
    val postAttn = Some(gain(name("post_attention_norm")))
    val ffnNorm  = gain(name("ffn_norm"))
    val gate     = matrix(name("ffn_gate"))
    val up       = matrix(name("ffn_up"))
    val down     = matrix(name("ffn_down"))
    val postFfn  = Some(gain(name("post_ffw_norm")))
    val scale    = Dequant.all(file.tensor(s"blk.$i.layer_output_scale.weight"))(0)

  private val blocks = Array.tabulate(config.layers)(Block(_))
  private val qWidth = Sizes.elements(heads, blocks.map(_.shape.headDim).max)
  private val hidden = backend.alloc(Sizes.elements(lanes, target.dim))
  private val input  = backend.alloc(Sizes.elements(lanes, 2, target.dim))
  private val x      = backend.alloc(Sizes.elements(lanes, dim))
  private val h      = backend.alloc(Sizes.elements(lanes, dim))
  private val q      = backend.alloc(Sizes.elements(lanes, qWidth))
  private val values = backend.alloc(Sizes.elements(lanes, qWidth))
  private val gate   = backend.alloc(Sizes.elements(lanes, config.ffnDim))
  private val up     = backend.alloc(Sizes.elements(lanes, config.ffnDim))

  /** The state of the sequence being drafted for: its target's cache, how many tokens are
    * committed in it, and how many of its rows were cut away (none for an assistant).
    */
  final case class Standing(cache: backend.KvCache, position: Int, cutAway: Int = 0)

  /** Starts a draft from a selected row of the target's final normalized states. */
  def seed(states: Buf, row: Int): Unit = seed(states, Seq(row))

  /** Starts a draft for several sequences at once: sequence `i` starts from row `rows(i)` of the states. */
  def seed(states: Buf, rows: Seq[Int]): Unit =
    require(rows.length <= lanes && rows.forall(_ >= 0), s"at most $lanes target state rows, none of them negative")
    for (row, lane) <- rows.zipWithIndex do backend.copy(states, Math.multiplyExact(row, target.dim), hidden, lane * target.dim, target.dim)

  /** `embed` has a scaled target token embedding for every sequence in `at`. Every query in
    * a draft has a rotary position equal to the number of committed target tokens of its
    * sequence. The last readable KV row is one earlier: `position` counts the committed
    * tokens, and the assistant's contract says no rows of the sequence have been cut away,
    * so row `position - 1` is the cache row of the last committed token (rows are cut only
    * for sequences that continue beyond their cache, and an assistant does not draft for
    * those). The output norm feeds both the vocabulary head and the recurrent projection.
    */
  private def advance(embed: Buf, at: Seq[Standing]): Unit =
    val n = at.length
    require(n >= 1 && n <= lanes, s"the assistant drafts for 1 to $lanes sequences in step")
    require(at.forall(_.position > 0), "a Gemma assistant needs at least one committed target token")
    require(at.forall(_.cutAway == 0), "a Gemma 4 assistant reads the target KV at row position - 1, which holds only when no rows have been cut away")
    for lane <- 0 until n do
      backend.copy(embed, lane * target.dim, input, 2 * lane * target.dim, target.dim)
      backend.copy(hidden, lane * target.dim, input, (2 * lane + 1) * target.dim, target.dim)
    backend.matmul(input, n)(pre -> x)
    for b <- blocks do
      if b.keys > 0 then
        backend.normalizedMatmul(x, b.attnNorm, n, dim, normEps, h)(b.query -> q)
        for (standing, lane) <- at.zipWithIndex do
          backend.prepareQueries(q, Span(lane, 1, standing.position), heads, b.shape.headDim, b.qNorm, normEps, b.rotation)
          backend.attention(q, standing.cache, b.producer, Span(lane, 1, standing.position - 1), heads, b.shape.kvHeads, b.shape.headDim, 1f, b.keys, values)
        backend.matmul(values, n)(b.output -> h)
        backend.residual(x, h, n, dim, b.postAttn, normEps)
      backend.normalizedMatmul(x, b.ffnNorm, n, dim, normEps, h)(b.gate -> gate, b.up -> up)
      backend.gatedMatmul(gate, up, n, config.ffnDim, Activation.Gelu)(b.down -> h)
      backend.residual(x, h, n, dim, b.postFfn, normEps, b.scale)
    backend.rmsNorm(x, outNorm, n, dim, normEps, h)
    backend.matmul(h, n)(post -> hidden)

  /** One step for every sequence in `at`: the logits that follow its token, in canonical order. */
  def steps(embed: Buf, at: Seq[Standing]): IndexedSeq[Array[Float]] =
    advance(embed, at)
    head.logits(h, at.length)

  /** The same step, reading only the `k` largest logits of each sequence. */
  def stepsTop(embed: Buf, at: Seq[Standing], k: Int): IndexedSeq[Top] =
    require(k > 0, "the assistant must select at least one token")
    backend.claimTop(config.vocabSize, k.min(config.vocabSize))
    advance(embed, at)
    head.top(h, at.length, k)
