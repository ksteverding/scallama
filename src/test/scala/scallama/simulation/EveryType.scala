package scallama.simulation

import scallama.{ExpertFixture, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.model.DeviceNeeds
import scallama.gguf.{GgmlType, GgufFile}
import scala.util.Random

/** Small models whose matrices are stored in every type there is, each in another. A new type is among them by itself. */
private[simulation] object EveryType:
  private val Dim     = 256
  private val HeadDim = 64
  private val Heads   = 4
  private val Experts = 4
  /** F8_E4M3 is served for one table of one family alone and refused by name everywhere else. */
  private val Types   = GgmlType.values.toVector.filter(_ != GgmlType.F8_E4M3)

  /** The types in turn, from layer to layer and matrix to matrix. */
  private final class Parts(seed: Long, types: Seq[GgmlType]):
    private val random = Random(seed)
    private val next   = Iterator.continually(types).flatten
    def matrix(name: String, dims: Int*): Seq[Tensor] = of(next.next(), name, dims*)
    def of(tpe: GgmlType, name: String, dims: Int*): Seq[Tensor] =
      ExpertFixture.stored(ExpertFixture.quantized(s"$name.weight", IArray(dims*), tpe, random.nextLong()))
    def turn(): GgmlType = next.next()
    def plain(name: String, sd: Double, base: Float, dims: Int*): Tensor =
      Tensor(s"$name.weight", dims, f32 = Vector.fill(dims.product)((sd * random.nextGaussian()).toFloat + base))

  private def attention(parts: Parts, at: String): Seq[Tensor] =
    parts.matrix(s"$at.attn_q", Heads * HeadDim, Dim) ++ parts.matrix(s"$at.attn_k", 2 * HeadDim, Dim) ++
      parts.matrix(s"$at.attn_v", 2 * HeadDim, Dim) ++ parts.matrix(s"$at.attn_output", Dim, Heads * HeadDim)

  private def file(family: String, types: Seq[GgmlType], layers: Int, more: (String, Meta)*)(layer: (Parts, String) => Seq[Tensor])(run: GgufFile => Unit): Unit =
    val parts = Parts(family.hashCode, types)
    val metadata = Seq("general.architecture" -> Meta.Str(family)) ++ (Seq(
      "block_count" -> Meta.Num(layers), "context_length" -> Meta.Num(Dim), "embedding_length" -> Meta.Num(Dim), "feed_forward_length" -> Meta.Num(Dim),
      "attention.head_count" -> Meta.Num(Heads), "attention.head_count_kv" -> Meta.Num(2), "attention.key_length" -> Meta.Num(HeadDim),
      "attention.value_length" -> Meta.Num(HeadDim), "attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f), "rope.freq_base" -> Meta.Real(10000f),
    ) ++ more).map((key, value) => s"$family.$key" -> value)
    val tensors = Seq(parts.plain("token_embd", 1, 0, 32, Dim), parts.plain("output_norm", 0.1, 1, Dim)) ++ parts.of(GgmlType.Q6_K, "output", 32, Dim) ++
      (0 until layers).flatMap { l =>
        val at = s"blk.$l"
        Seq(parts.plain(s"$at.attn_norm", 0.1, 1, Dim), parts.plain(s"$at.ffn_norm", 0.1, 1, Dim)) ++ layer(parts, at)
      }
    MadeUpGguf.withFile(metadata, tensors)(run)

  private val PerLayer = 7
  def dense(run: GgufFile => Unit): Unit = file("llama", Types, (Types.size + PerLayer - 1) / PerLayer) { (parts, at) =>
    attention(parts, at) ++ Seq("gate", "up", "down").flatMap(name => parts.matrix(s"$at.ffn_$name", Dim, Dim))
  }(run)

  /** The card takes the experts as they are stored, or refuses the file by the name of the type. */
  private val AsStored = Types.filter(DeviceNeeds.nativeFormats)
  require(AsStored.size >= 20, s"the card reads only $AsStored as stored")

  /** The types in `Shares` models. The two matrices before the gate have one type, and the one behind it the next. */
  val Shares = 3
  private val Shared = AsStored.grouped((AsStored.size + Shares - 1) / Shares).toVector
  def experts(share: Int)(run: GgufFile => Unit): Unit = file("qwen3moe", Shared(share), (Shared(share).size + 1) / 2, "expert_count" -> Meta.Num(Experts), "expert_used_count" -> Meta.Num(2),
    "expert_feed_forward_length" -> Meta.Num(Dim)) { (parts, at) =>
    val (in, out) = (parts.turn(), parts.turn())
    def plain(name: String, rows: Int) = parts.plain(s"$at.$name", 0.06, 0, rows, Dim)
    Seq(plain("attn_q", Heads * HeadDim), plain("attn_k", 2 * HeadDim), plain("attn_v", 2 * HeadDim), plain("attn_output", Dim),
      parts.plain(s"$at.attn_q_norm", 0.1, 1, HeadDim), parts.plain(s"$at.attn_k_norm", 0.1, 1, HeadDim), parts.plain(s"$at.ffn_gate_inp", 0.2, 0, Experts, Dim)) ++
      parts.of(in, s"$at.ffn_gate_exps", Experts, Dim, Dim) ++ parts.of(in, s"$at.ffn_up_exps", Experts, Dim, Dim) ++ parts.of(out, s"$at.ffn_down_exps", Experts, Dim, Dim)
  }(run)
