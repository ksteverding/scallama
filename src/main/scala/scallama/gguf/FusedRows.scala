package scallama.gguf

import scala.collection.immutable.VectorMap

/** Tensors that a family's files store as one tensor, with their rows one after the other,
  * taken apart under the names every other family gives the parts. Phi 3 and 4 store the
  * projections to queries, keys and values of a layer as `attn_qkv`, and the two halves of its
  * feed-forward block as one `ffn_up`. A row of a tensor is whole blocks of its type (the
  * reader checks that), so a part is a slice of the file and nothing is copied. The rest of
  * the engine sees a file of the common layout.
  */
private[gguf] object FusedRows:
  private val Qkv = """(blk\.\d+\.)attn_qkv\.weight""".r
  private val Up  = """(blk\.\d+\.)ffn_up\.weight""".r

  /** The families whose files store tensors in this way. */
  private val families = Set("phi3")

  /** @param setting a number of the family's metadata, by its name without the family's prefix */
  def apart(
      architecture: Option[String],
      tensors: VectorMap[String, TensorInfo],
      setting: String => Option[Int] = _ => None,
  ): VectorMap[String, TensorInfo] =
    def remap(parts: Slicer => Seq[(String, TensorInfo)]) =
      VectorMap.from(tensors.iterator.flatMap { (name, tensor) =>
        if tensor.shape.length == 2 then parts(Slicer(name, tensor, tensors.contains))
        else Seq(name -> tensor)
      })

    architecture match
      case Some(family) if families(family)     => remap(_.phiParts)
      case Some(family) if sharedInputs(family) => remap(_.sharedInputParts(setting))
      case _                                    => tensors

  /** The families with linear attention whose files may store products of one input as one tensor. */
  private val sharedInputs = Set("qwen35", "qwen35moe", "qwen4exp")
  private val QkvGate    = """(blk\.\d+\.)attn_qkv_gate\.weight""".r
  private val BetaAlpha  = """(blk\.\d+\.)ssm_beta_alpha\.weight""".r
  private val DownInject = """(blk\.\d+\.hc_(?:attn|ffn)_)down_inject\.weight""".r

  private final class Slicer(name: String, tensor: TensorInfo, present: String => Boolean):
    private def part(called: String, from: Int, count: Int) =
      if called != name && present(called) then
        throw GgufError(s"tensor '$name': the file also has '$called', which is a part of it: the file is damaged")
      called -> rows(tensor, called, from, count)

    private def split(first: String, second: String, behind: Option[Int]): Seq[(String, TensorInfo)] =
      val last = behind.filter(n => n > 0 && n < tensor.rows).getOrElse {
        throw GgufError(s"tensor '$name': its ${tensor.rows} rows cannot be taken apart by the file's settings: the file is damaged")
      }
      val boundary = tensor.rows - last
      Seq(part(first, 0, boundary), part(second, boundary, last))

    /** Products of one input stored as one tensor. They are the projection of linear attention
      * with that of its output gate behind it, the two rates, and in Qwen4 a mixer's low-rank
      * product with the rows that weigh the streams behind it. Files of Qwen3.5 have the first
      * two apart, or, from newer converters, as one tensor.
      */
    def sharedInputParts(setting: String => Option[Int]): Seq[(String, TensorInfo)] =
      name match
        case QkvGate(block) =>
          val gate = for
            width <- setting("ssm.state_size")
            heads <- setting("ssm.time_step_rank")
            if width > 0 && heads > 0
            rows = width.toLong * heads
            if rows < tensor.rows
          yield rows.toInt
          split(block + "attn_qkv.weight", block + "attn_gate.weight", gate)
        case BetaAlpha(block) =>
          split(block + "ssm_beta.weight", block + "ssm_alpha.weight", Option.when(tensor.rows % 2 == 0)(tensor.rows / 2))
        case DownInject(mixer) =>
          split(mixer + "down.weight", mixer + "inject.weight", setting("hyper_connection.count"))
        case _ => Seq(name -> tensor)

    /** Queries are as wide as the model, which is the tensor's input width. Keys and values
      * share what is left in equal parts, with queries first, then keys, then values. Of the
      * feed-forward tensor, the first half is the gate, which is activated, and the second half is
      * what it is multiplied with.
      */
    def phiParts: Seq[(String, TensorInfo)] =
      name match
        case Qkv(block) =>
          val keys = (tensor.rows - tensor.cols) / 2
          if keys <= 0 || tensor.cols + 2 * keys != tensor.rows then
            throw GgufError(s"tensor '$name': ${tensor.rows} rows are not queries of ${tensor.cols} " +
              "and keys and values of equal width: the file is damaged")
          Seq(
            part(block + "attn_q.weight", 0, tensor.cols),
            part(block + "attn_k.weight", tensor.cols, keys),
            part(block + "attn_v.weight", tensor.cols + keys, keys),
          )
        // A file that has its gate as a separate tensor already has the common layout for that part.
        case Up(block) if !present(block + "ffn_gate.weight") =>
          if tensor.rows % 2 != 0 then throw GgufError(s"tensor '$name': ${tensor.rows} rows are not two halves: the file is damaged")
          Seq(part(block + "ffn_gate.weight", 0, tensor.rows / 2), part(name, tensor.rows / 2, tensor.rows / 2))
        case _ => Seq(name -> tensor)

  /** `count` rows of a matrix from row `from`, as a tensor of their own. */
  private[gguf] def rows(tensor: TensorInfo, called: String, from: Int, count: Int): TensorInfo =
    val bytes = tensor.tpe.byteSize(tensor.cols.toLong)
    val data  = tensor.data.asSlice(from * bytes, count * bytes)
    TensorInfo(called, IArray(count, tensor.cols), tensor.tpe, data, tensor.factors)
