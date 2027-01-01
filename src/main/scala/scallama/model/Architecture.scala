package scallama.model

import scallama.Sizes
import scallama.backend.{Activation, RopePairing}

/** A supported model family. It holds the family's GGUF architecture name and the
  * conventions that the file's metadata does not spell out.
  */
enum Architecture(val id: String, val ropePairing: RopePairing, val activation: Activation = Activation.Silu):
  /** Pre-norm decoder with per-head RMS normalization of queries and keys. */
  case Qwen3 extends Architecture("qwen3", RopePairing.SplitHalf)

  /** The generation before Qwen3. It has no normalization of queries and keys, and a bias on
    * each of the attention projections. DeepSeek's small reasoning models are of this kind.
    */
  case Qwen2 extends Architecture("qwen2", RopePairing.SplitHalf)

  /** Qwen3 that also takes images. Positions have three axes (time, row and column), and an
    * image comes with extra rows that are added to the state after the first layers.
    */
  case Qwen3Vl extends Architecture("qwen3vl", RopePairing.SplitHalf)

  /** Qwen3 whose feed-forward blocks are mixtures of experts. */
  case Qwen3Moe extends Architecture("qwen3moe", RopePairing.SplitHalf)

  /** Three layers of linear attention (the gated delta rule) for every one layer of attention,
    * whose output has a gate. Only the front of a head vector rotates with position. The
    * decision models are of this kind.
    */
  case Qwen35 extends Architecture("qwen35", RopePairing.SplitHalf)

  /** Qwen3.5's layers with a mixture of experts in place of the dense feed-forward block. In
    * addition to the routed experts, every row goes through one shared expert, whose output
    * is multiplied by a sigmoid of its own.
    */
  case Qwen35Moe extends Architecture("qwen35moe", RopePairing.SplitHalf)

  /** Qwen4 runs Qwen3.5's recurrent and attention layers on four residual streams. A mixer
    * combines the streams before each sub-block and distributes the result with one weight
    * per stream. A final mixer joins the streams before the output. All rows share one expert
    * alongside the routed ones. One layer adds hashed n-gram embeddings. Both backends read
    * the whole history until the indexer needs to select a subset of its blocks.
    */
  case Qwen4 extends Architecture("qwen4exp", RopePairing.SplitHalf)

  /** It has three residual streams, three recurrent updates per token and attention over
    * individual tokens chosen by an indexer. The feed-forward blocks square ReLU after tanh
    * saturation.
    */
  case NemoChonk extends Architecture("nemochonk", RopePairing.Adjacent)

  /** One Mamba-2, attention or expert branch per residual block. */
  case NemotronHMoe extends Architecture("nemotron_h_moe", RopePairing.Adjacent, Activation.Relu)

  /** Alternating local and full attention with per-head sinks and biased routed experts. */
  case GptOss extends Architecture("gpt-oss", RopePairing.SplitHalf, Activation.GptOss)

  /** Flint 1.1: dense leading blocks, then routed experts with one shared expert added to
    * their sum. It has per-head attention sinks, a sliding window and rotary positions each
    * switched per layer, and a sigmoid router whose routing weights are normalized.
    */
  case Flint extends Architecture("flint", RopePairing.SplitHalf)

  /** Qwen3.5 with a decision head that answers all the questions of a prompt together. */
  case Clef extends Architecture("clef", RopePairing.SplitHalf)

  /** LFM3 (Liquid): layers of a short convolution over the last few tokens take turns with
    * layers of attention, some of them over a window. Each head of attention has a gate, and
    * every sub-block is normalized before and after.
    */
  case Lfm3 extends Architecture("lfm3", RopePairing.SplitHalf)

  /** LFM2, its predecessor: the same two kinds of layer without the gate and the norms after. */
  case Lfm2 extends Architecture("lfm2", RopePairing.SplitHalf)

  /** LFM2.5 uses LFM2's mixers. It has dense feed-forward blocks followed by layers of
    * sigmoid-routed experts. A bias affects which experts a row chooses.
    */
  case Lfm2Moe extends Architecture("lfm2moe", RopePairing.SplitHalf)

  /** Llama-style pre-norm decoder with configurable attention, residual and logit scales. */
  case Granite extends Architecture("granite", RopePairing.Adjacent)

  /** The original Llama layout; Granite without the scales. */
  case Llama extends Architecture("llama", RopePairing.Adjacent)

  /** Llama's dense layers with grouped-query attention and YaRN positions. A factor on the
    * queries grows with position past the original context (Mistral 3).
    */
  case Mistral3 extends Architecture("mistral3", RopePairing.Adjacent)

  /** Phi 3 and 4: the Llama decoder with tied output. Its files store queries, keys and
    * values as one tensor and the feed-forward halves as another (`gguf.FusedRows` takes them
    * apart). The long-context checkpoints divide each rotary frequency by a factor of the
    * file's, of two sets ([[LongRope]]).
    */
  case Phi3 extends Architecture("phi3", RopePairing.SplitHalf)

  /** Sandwich-norm decoder that alternates sliding-window layers with global ones of a
    * different head size. It normalizes values and soft-caps its logits.
    */
  case Gemma4 extends Architecture("gemma4", RopePairing.SplitHalf, Activation.Gelu)

  /** The predecessor of Gemma 4: the same sandwich of norms, with five sliding-window layers
    * before every global one, whose rotary positions are compressed.
    */
  case Gemma3 extends Architecture("gemma3", RopePairing.SplitHalf, Activation.Gelu)

  /** The generation before that: a sliding-window layer and a global one in turns, positions
    * that rotate alike in both, and attention scores that are soft-capped like the logits.
    */
  case Gemma2 extends Architecture("gemma2", RopePairing.SplitHalf, Activation.Gelu)

  /** Gemma 4's layers as an embedding model: local layers see a centered window, global
    * layers see the whole text, and its output projects the final states to the width of the
    * vectors.
    */
  case GemmaEmbedding2 extends Architecture("gemma-embedding2", RopePairing.SplitHalf, Activation.Gelu)

  /** Bidirectional post-norm encoder with a learned position table. */
  case Bert extends Architecture("bert", RopePairing.Adjacent, Activation.Gelu)

  /** The rotary encoder with fused QKV and a gated feed-forward block. */
  case NomicBert extends Architecture("nomic-bert", RopePairing.SplitHalf)

  /** A looped mixture-of-experts transformer. The layers from `loop.start` until `loop.end`
    * run `loop.count` passes with the same weights. Each pass attends over the outputs of
    * earlier blocks with a learned relative-position bias and a sink. Convolutions shorten its
    * keys and values, and messages from the previous pass are gated into every core layer.
    * The engine treats every call of a layer as a layer of its own (`Loop`). Package
    * `scallama.model.inkling2` is the reference pass its tests compare it with.
    */
  case Inkling2Loop extends Architecture("inkling2_loop", RopePairing.Adjacent)

  /** Dense decoder with sandwich norms whose post norms use another epsilon. It has a gate on
    * every attention output, QK norms, embeddings normalized without a scale, sliding windows
    * and no rotation on the full layers. Muse Glimmer is of this kind.
    */
  case MuseGlimmer extends Architecture("muse-glimmer", RopePairing.Adjacent)

  /** A block drafter. It borrows its target's vocabulary and cannot generate on its own. */
  case Dflash extends Architecture("dflash", RopePairing.SplitHalf)

  def textEncoder: Boolean = this == Bert || this == NomicBert

  /** Whether the family's image encoder is a Pixtral one (NemoChonk and Mistral 3). */
  def pixtral: Boolean = this == NemoChonk || this == Mistral3

  /** Whether the layers are those of Qwen3.5. */
  def likeQwen35: Boolean = this == Qwen35 || this == Qwen35Moe || this == Clef

  /** Whether the file gives the number of dense layers before the first routed layer. */
  def denseFirst: Boolean = this == Flint || this == Lfm2Moe

  /** Whether token embeddings are multiplied by the square root of the model's width. */
  def scalesEmbeddings: Boolean = this == Gemma2 || this == Gemma3 || this == Gemma4 || this == GemmaEmbedding2

  /** Whether values are normalized per head, like queries and keys. */
  def normalizesValues: Boolean = this == Gemma4 || this == GemmaEmbedding2

  /** Whether only the front of a head vector rotates with position, by the file's count. */
  def turnsFront: Boolean = likeQwen35 || this == Qwen4 || this == Phi3

  /** Whether the token embeddings are RMS-normalized without a scale before the first layer. */
  def normalizesEmbeddings: Boolean = this == MuseGlimmer

  /** The epsilon of the normalizations after a sub-block, where the family has one of its own. */
  def postNormEps: Option[Float] = if this == MuseGlimmer then Some(1e-8f) else None

  /** Whether `logit_scale` multiplies the logits. In Granite's files it divides them. */
  def multipliesLogits: Boolean = this == MuseGlimmer

  /** Whether only the layers that see a sliding window rotate with position. */
  def turnsWindowedOnly: Boolean = this == MuseGlimmer

  /** Whether the engine has a pass that runs the family: a drafter is no model. */
  def runnable: Boolean = this != Dflash

object Architecture:
  def parse(id: String): Either[String, Architecture] =
    values.find(_.id == id).toRight(unsupported(id))

  /** What is said of a model whose family the engine does not run. Only the families it runs
    * are named, so an unknown one is not offered back as a choice.
    */
  def unsupported(id: String): String =
    s"'$id' is a family of models this engine does not run: it runs ${values.filter(_.runnable).map(_.id).mkString(", ")} (docs/models.md lists the models that were tried)."

/** How an embedding model makes one vector of a text from its states at the text's tokens. */
enum Pooling:
  /** Their mean. */
  case Mean

  /** The state at the first token. */
  case First

  /** The state at the last token: what a causal model has after reading everything. */
  case Last

  /** The vector of a text of `rows` tokens with the states `states` (rows of `dim`), brought to
    * length one, because embeddings are compared by their angle.
    */
  def apply(states: Array[Float], dim: Int): Array[Float] =
    val rows = states.length / dim
    val pooled = this match
      case Mean  => Array.tabulate(dim)(d => (scallama.sumOf(rows)(r => states(r * dim + d)) / rows).toFloat)
      case First => states.take(dim)
      case Last  => states.takeRight(dim)
    val length = Math.sqrt(scallama.sumOf(dim)(d => pooled(d).toDouble * pooled(d)))
    if length > 0 then pooled.map(v => (v / length).toFloat) else pooled

object Pooling:
  /** By the number GGUF files use for it. */
  def parse(code: Int): Option[Pooling] = code match
    case 1 => Some(Mean)
    case 2 => Some(First)
    case 3 => Some(Last)
    case _ => None

/** The attention geometry of one layer.
  *
  * @param window      the GGUF sliding window. Whole Gemma texts use half as an inclusive radius.
  * @param ropeFactors whether the file's per-frequency divisors apply to this layer
  * @param ropeScale   what positions are multiplied by before they rotate the rotary pairs
  * @param rotated     how many of a head's components rotate with position, if not all
  * @param borrowed    the earlier layer whose cached keys and values this one attends to, if
  *                    it caches none of its own
  */
final case class AttentionShape(
    headDim: Int,
    kvHeads: Int,
    window: Int,
    ropeBase: Float,
    ropeFactors: Boolean,
    ropeScale: Float = 1f,
    rotated: Option[Int] = None,
    borrowed: Option[Int] = None,
):
  /** The values that one row keeps of its keys, and as many of its values. */
  def kvWidth: Int = Sizes.elements(kvHeads, headDim)

  private[model] def frequencies(divisors: Option[Array[Float]], yarn: Option[Yarn]): Array[Double] =
    val turning = rotated.getOrElse(headDim)
    Array.tabulate(headDim / 2) { pair =>
      if pair >= turning / 2 then 0.0
      else
        val frequency = ropeScale * Math.pow(ropeBase, -2.0 * pair / turning) / divisors.fold(1.0)(_(pair).toDouble)
        yarn.fold(frequency)(_.frequency(frequency, pair, turning, ropeBase))
    }

object AttentionShape:
  /** A head count times a head width. A product that is too large is refused with the name of `key`. */
  private[model] def checkedWidth(count: Int, width: Int, key: String): Int =
    require(count >= 0, s"$key is $count, where a count of heads cannot be negative")
    Sizes.product(count, width)(s"$key gives $count heads of $width values, more than a width can hold")

/** How a decision model answers. It gives the head that reads the answer and the temperatures
  * that soften its probabilities, by kind of question (and, for some, by number of options).
  *
  * @param levelBias what a file adds to the score of a level of a scale, by (levels, level)
  */
final case class DecisionHead(kind: DecisionKind, temperatures: Map[String, Float], levelBias: Map[(Int, Int), Float] = Map.empty)

enum DecisionKind(val id: String):
  /** Every option ends in a marker; the state at the end of the prompt points at one of them. */
  case Kev extends DecisionKind("kev")

  // In the kinds that follow, the options are lettered, and the answer is the letter the model
  // would write next. They differ in the prompt they were trained on.

  /** Tev1 and others after Perplexity's decider: the task as one line of JSON. */
  case PplxDecider extends DecisionKind("pplx-decider")

  /** Nimble: all the questions of a request as a schema, and the one that is asked. */
  case Nimble extends DecisionKind("nimble")

  /** D3: state, question and options as plain text. */
  case VllmD3 extends DecisionKind("vllm-d3")

  /** D1 on LFM2: a user turn, answered with a code, with yes or no, or with a digit. */
  case Lfm2D1 extends DecisionKind("lfm2-d1")

  /** D1 Omni: an encoder that reads the prompt in both directions, and a head of its own that
    * gives a score to the token that stands for each option.
    */
  case Lfm2D1Omni extends DecisionKind("lfm2-d1-omni")

  /** Clef: one prompt with every question and option, and a head that scores them together. */
  case Clef extends DecisionKind("clef")

object DecisionKind:
  def parse(id: String): Option[DecisionKind] = values.find(_.id == id)

