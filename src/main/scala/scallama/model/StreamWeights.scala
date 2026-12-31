package scallama.model

import scallama.backend.{Backend, NgramWeights, StreamMixer, StreamSize, WeightLoader}
import scallama.gguf.{GgufFile, TensorInfo}

/** What a model with several residual streams (Qwen4) has in place of normalizations. It has
  * a mixer before each sub-block and one before the output, a shared expert in addition to
  * the routed experts, and in one layer the weights of the hashed n-gram embeddings. The
  * n-gram table itself stays in the file: a pass reads the few rows it needs.
  */
private[model] final class StreamWeights[B <: Backend & Singleton](val backend: B, gguf: GgufFile, config: ModelConfig, shape: StreamShape, offset: Int):
  import backend.Weight
  import config.dim

  require(backend.hasStreams, s"${backend.name} has no kernels for a model of several residual streams yet: the processor's backend runs it")
  val size: StreamSize = StreamSize(shape.count, dim)
  private val width    = size.width

  private val load = WeightLoader[backend.type](backend, gguf)
  private def matrix(name: String, rows: Int, cols: Int): Weight = load.matrix(name, rows, cols)
  private def floats(name: String, rows: Int, cols: Int): Weight =
    require(StreamWeights.floats(gguf.tensor(name)), s"$name is not among the tensors that are loaded as floats")
    load.floats(name, rows, cols)

  /** The gain of a normalization of every stream: one vector, stream after stream. */
  private def gain(name: String): Weight = floats(name, 1, width)

  private def mixer(prefix: String, shares: Boolean): StreamMixer[Weight] =
    StreamMixer(gain(s"${prefix}norm.weight"), matrix(s"${prefix}down.weight", shape.lowRank, width), matrix(s"${prefix}up.weight", width, shape.lowRank),
      Option.when(shares)(matrix(s"${prefix}inject.weight", shape.count, width)))

  /** An expert that every row goes through, in addition to the experts it is routed to. It is
    * a feed-forward block `hidden` wide, and `share` is a vector whose product with the row
    * says how much of the expert counts.
    */
  final case class Shared(gate: Weight, up: Weight, down: Weight, share: Weight, hidden: Int)

  final class Layer(i: Int):
    private def named(name: String) = s"blk.$i.$name.weight"
    val beforeMixer: StreamMixer[Weight]       = mixer(s"blk.$i.hc_attn_", shares = true)
    val beforeFeedForward: StreamMixer[Weight] = mixer(s"blk.$i.hc_ffn_", shares = true)
    val shared: Option[Shared] = gguf.tensorOpt(named("ffn_up_shexp")).map { up =>
      Shared(matrix(named("ffn_gate_shexp"), up.rows, dim), matrix(up.name, up.rows, dim), matrix(named("ffn_down_shexp"), dim, up.rows),
        backend.weight { val t = gguf.tensor(named("ffn_gate_inp_shexp")); require(t.elems == dim, s"${t.name} has ${t.elems} values for a width of $dim"); t.asRow },
        up.rows)
    }
    val ngrams: Option[NgramWeights[Weight]] = config.ngrams.filter(_.layer == i).map { n =>
      require(n.heads.toLong * n.width == dim, s"${n.heads} n-gram rows of ${n.width} are not the model's width of $dim")
      NgramWeights(matrix(named("ple_key"), width, dim), matrix(named("ple_value"), dim, dim), gain(named("ple_norm_key")),
        gain(named("ple_norm_query")), gain(named("ple_norm_conv")), floats(named("ple_conv1d"), width, n.kernel))
    }

  val layers: IArray[Layer] = IArray.tabulate(config.layers)(i => Layer(offset + i))
  private val prefix = s"blk.$offset.nextn."
  val beforeOutput: StreamMixer[Weight] = mixer(if offset == 0 then "output_hc_" else prefix + "hc_head_", shares = false)
  val table: Option[TensorInfo] = config.ngrams.map(_ => gguf.tensor("per_layer_token_embd.weight"))
  val widestShared: Int = layers.flatMap(_.shared).map(_.hidden).maxOption.getOrElse(0)

private[model] object StreamWeights:
  private val Floats = Set("hc_attn_norm", "hc_ffn_norm", "output_hc_norm", "hc_head_norm",
    "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d")

  /** Whether `t` is loaded as F32, whatever format the file stores it in: the gains of the mixers
    * and of the n-gram embeddings, and the taps of their convolution.
    */
  def floats(t: TensorInfo): Boolean = Floats(t.name.stripSuffix(".weight").split('.').last)
