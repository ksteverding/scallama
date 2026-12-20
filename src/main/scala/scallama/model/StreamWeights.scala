package scallama.model

import scallama.backend.{Backend, NgramWeights, StreamMixer, StreamSize}
import java.lang.foreign.{Arena, MemorySegment}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}

/** What a model of several residual streams (Qwen4) has in place of normalizations: a mixer
  * before each sub-block and one before the output, a shared expert beside the routed ones,
  * and in one layer the weights of the hashed n-gram embeddings. The n-gram table itself
  * stays in the file: a pass reads the few rows it needs.
  */
private[model] final class StreamWeights[B <: Backend & Singleton](val backend: B, gguf: GgufFile, config: ModelConfig, shape: StreamShape, offset: Int):
  import backend.Weight
  import config.dim

  require(backend.hasStreams, s"${backend.name} has no kernels for a model of several residual streams yet: the processor's backend runs it")
  val size: StreamSize = StreamSize(shape.count, dim)
  private val width    = size.width

  /** A tensor placed as `rows × cols`, whatever shape of that many values the file gives it. */
  private def shaped(name: String, rows: Int, cols: Int): Weight =
    val t = gguf.tensor(name)
    require(t.elems == rows.toLong * cols, s"$name is ${t.shape.mkString("[", "×", "]")}, where the model's streams need $rows × $cols values")
    // Gains and taps are few: where the file stores them in another form, they are decoded here.
    val floats = if t.tpe == GgmlType.F32 then t.data else Arena.ofAuto().allocate(t.elems * 4L, 4).copyFrom(MemorySegment.ofArray(Dequant.all(t)))
    backend.weight(TensorInfo(t.name, if rows == 1 then IArray(cols) else IArray(rows, cols), GgmlType.F32, floats))

  private def matrix(name: String, rows: Int, cols: Int): Weight =
    val t = gguf.tensor(name)
    require(t.shape.sameElements(Seq(rows, cols)), s"$name is ${t.shape.mkString("[", "×", "]")}, where the model's streams need [$rows×$cols]")
    backend.weight(t)

  /** The gain of a normalization of every stream: one vector, stream after stream. */
  private def gain(name: String): Weight = shaped(name, 1, width)

  private def mixer(prefix: String, shares: Boolean): StreamMixer[Weight] =
    StreamMixer(gain(s"${prefix}norm.weight"), matrix(s"${prefix}down.weight", shape.lowRank, width), matrix(s"${prefix}up.weight", width, shape.lowRank),
      Option.when(shares)(matrix(s"${prefix}inject.weight", shape.count, width)))

  /** An expert every row goes through, beside those it is routed to: a feed-forward block
    * `hidden` wide, and `share`, the row's product with which says how much of it counts.
    */
  final case class Shared(gate: Weight, up: Weight, down: Weight, share: Weight, hidden: Int)

  final class Layer(i: Int):
    private def named(name: String) = s"blk.$i.$name.weight"
    val beforeMixer: StreamMixer[Weight]       = mixer(s"blk.$i.hc_attn_", shares = true)
    val beforeFeedForward: StreamMixer[Weight] = mixer(s"blk.$i.hc_ffn_", shares = true)
    val shared: Option[Shared] = gguf.tensorOpt(named("ffn_up_shexp")).map { up =>
      Shared(matrix(named("ffn_gate_shexp"), up.rows, dim), matrix(up.name, up.rows, dim), matrix(named("ffn_down_shexp"), dim, up.rows),
        backend.weight { val t = gguf.tensor(named("ffn_gate_inp_shexp")); require(t.elems == dim, s"${t.name} has ${t.elems} values for a width of $dim"); TensorInfo(t.name, IArray(1, dim), t.tpe, t.data) },
        up.rows)
    }
    val ngrams: Option[NgramWeights[Weight]] = config.ngrams.filter(_.layer == i).map { n =>
      require(n.heads * n.width == dim, s"${n.heads} n-gram rows of ${n.width} are not the model's width of $dim")
      NgramWeights(matrix(named("ple_key"), width, dim), matrix(named("ple_value"), dim, dim), gain(named("ple_norm_key")),
        gain(named("ple_norm_query")), gain(named("ple_norm_conv")), shaped(named("ple_conv1d"), width, n.kernel))
    }

  val layers: IArray[Layer] = IArray.tabulate(config.layers)(i => Layer(offset + i))
  private val prefix = s"blk.$offset.nextn."
  val beforeOutput: StreamMixer[Weight] = mixer(if offset == 0 then "output_hc_" else prefix + "hc_head_", shares = false)
  final class Prediction:
    require(offset > 0, "the prediction head follows the target")
    val embedding = shaped(prefix + "enorm.weight", 1, dim)
    val hidden = gain(prefix + "hnorm.weight")
    val projection = matrix(prefix + "eh_proj.weight", dim, 2 * dim)

  // llama.cpp multiplies the rows of a table stored with a scale of its own by it; no file seen has one.
  require(gguf.tensorOpt("per_layer_token_embd.scale").isEmpty, "an n-gram table with a scale of its own is not read yet")
  val table: Option[TensorInfo] = config.ngrams.map(_ => gguf.tensor("per_layer_token_embd.weight"))
  val widestShared: Int = layers.flatMap(_.shared).map(_.hidden).maxOption.getOrElse(0)
