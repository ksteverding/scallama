package scallama.cuda

import scallama.gguf.GgmlType
import scala.reflect.ClassTag
import java.util.Locale

/** Entry points for integer projections, by weight format and number of inputs. For stable
  * Q4_K and Q6_K single-row products, every warp count assigned to a weight row uses the same
  * FP64 reduction tree.
  */
private[cuda] object KernelRows:
  val MaxRowsPerPass = 8 // NMAX in kernels.cu

  /** The most blocks a launch can have in its second dimension (`grid.y`), which is a CUDA
    * limit. A pass with more rows than this takes several launches.
    */
  val MaxGridY = 65535

  /** Columns per step of a laid-out tile in tensor.cu, half of a 256-weight block. */
  val LaidColumns = 128

  // In q4_half_tiles two threads read each weight row and each pair of warps takes 32 inputs.
  inline val HalfTileRows = 128
  inline val HalfTileInputs = 128

  // All integer formats have kernels for one to eight rows. Only some formats have both
  // batch layouts in tensor.cu (tiled and laid out).
  val TiledFormats = Set(GgmlType.MXFP4, GgmlType.Q4_0, GgmlType.Q8_0, GgmlType.Q2_0,
    GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K)

  /** Formats that have every kernel the other formats have, for both input widths. These
    * kernels are compiled only for a model that stores weights in one of these formats
    * (`Kernels.added`). Each group is for one define that adds entry points to kernels.cu and
    * tensor.cu. The codebooks form a group of their own, because they add half as much again
    * to the first start of a model with IQ4_XS.
    */
  enum Added(val define: String, val formats: Set[GgmlType]):
    case Uneven extends Added("UNEVEN", Set(GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.NVFP4))
    case Codebook extends Added("CODEBOOK",
      Set(GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S))

  val AddedFormats: Set[GgmlType] = Added.values.toSet.flatMap(_.formats)
  val LowBitK = Set(GgmlType.Q2_K, GgmlType.Q3_K)
  def symbol(tpe: GgmlType): String = tpe.toString.toLowerCase(Locale.ROOT)

  /** The formats that have tile kernels for a few rows of 8-bit inputs, and those kernels' names. */
  val FewNames: Map[GgmlType, String] =
    (Set(GgmlType.MXFP4, GgmlType.Q4_0, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K) ++ AddedFormats).map(t => t -> s"few_${symbol(t)}_i8").toMap

  /** For each format, the name of the kernel that decodes it to float16 and how many weights one
    * thread decodes.
    */
  val Decoded: Map[GgmlType, (String, Int)] =
    def by(perThread: Int, formats: GgmlType*) = formats.map(t => t -> (s"dequant_${symbol(t)}", perThread))
    (by(1, GgmlType.BF16) ++ by(4, GgmlType.Q2_K, GgmlType.Q3_K) ++ by(16, GgmlType.Q6_K) ++
      by(8, Seq(GgmlType.MXFP4, GgmlType.Q4_0, GgmlType.Q8_0, GgmlType.Q2_0, GgmlType.Q4_K, GgmlType.Q5_K) ++ AddedFormats*)).toMap +
      (GgmlType.F32 -> ("to_half", 1))

  val WideFormats: Map[GgmlType, String] = Map(
    GgmlType.Q4_K -> "q4_k", GgmlType.Q6_K -> "q6_k", GgmlType.Q8_0 -> "q8_0", GgmlType.Q4_0 -> "q4_0",
  )

  val ExtendedWideFormats: Map[GgmlType, String] = WideFormats + (GgmlType.Q5_K -> "q5_k")

  val ExtendedWideExpertFormats: Set[GgmlType] = Set(GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.Q8_0)

  val BaseWideTileFormats: Set[GgmlType] = Set(GgmlType.Q4_K, GgmlType.Q4_0, GgmlType.Q6_K)

  def wideTileFormats(extended: Boolean): Set[GgmlType] =
    (if extended then ExtendedWideFormats.keySet else BaseWideTileFormats) ++ AddedFormats

  private def wideFormats(extended: Boolean, added: Set[GgmlType]): Map[GgmlType, String] =
    (if extended then ExtendedWideFormats else WideFormats) ++ added.map(t => t -> symbol(t))

  /** Whether experts of a format have kernels that read 16-bit inputs. */
  def wideExpert(tpe: GgmlType, extended: Boolean): Boolean =
    AddedFormats(tpe) || (if extended then ExtendedWideExpertFormats(tpe) else groupedSingleton(tpe))

  /** Input rows per tile of a warp in FEW_EPILOGUE. */
  inline val FewInputs = 8

  def few[K: ClassTag](kernel: String => K, name: String): Kernels.FewRows[K] =
    Kernels.FewRows(Kernels.TileInputTiles.map(n => kernel(if n == 1 then name else s"${name}_t$n")))

  def wideGroups[K: ClassTag](kernel: String => K, extended: Boolean, added: Set[GgmlType]): Map[GgmlType, Kernels.FewRows[K]] =
    wideFormats(extended, added).filter((t, _) => wideExpert(t, extended)).map { (t, name) => t -> few(kernel, s"few_${name}_i16_grouped") }

  // Gemma 4 12B's Q6_K rows also take the tiles. With eight requests together, Gemma 4 12B
  // made 190 tokens/s against 156 on an RTX A4000. Q5_K and Q8_0 tiles
  // take part only with routed experts (extended): Gemma 4, Qwen3.5, LFM2.5 and Qwen4.
  def wideTiles[K: ClassTag](kernel: String => K, extended: Boolean, added: Set[GgmlType]): Map[GgmlType, Kernels.FewRows[K]] =
    wideFormats(extended, added).filter((t, _) => wideTileFormats(extended)(t)).map((t, name) => t -> few(kernel, s"few_${name}_i16"))

  /** The formats whose experts also multiply a prompt's rows in float16, and the defines
    * `experts.cu` is compiled with for each.
    */
  val HalfFormats: Map[GgmlType, Map[String, String]] =
    Map(GgmlType.Q4_K -> "Q4K", GgmlType.Q5_K -> "Q5K", GgmlType.Q6_K -> "Q6K", GgmlType.IQ4_XS -> "IQ4XS").map((t, name) => t -> Map("EXPERT_WEIGHTS" -> name)) ++
      Added.Codebook.formats.map(t => t -> Map("EXPERT_WEIGHTS" -> s"Codebook<${t.id}>", Added.Codebook.define -> "1"))

  /** The formats whose expert groups of one or two rows have an FP32 product, and the defines
    * `expert_pairs.cu` is compiled with for each.
    */
  val PairFormats: Map[GgmlType, Map[String, String]] =
    val coded = Added.Codebook.formats
    (Set(GgmlType.MXFP4, GgmlType.Q4_0, GgmlType.Q4_K, GgmlType.Q6_K) ++ LowBitK ++ coded).map { t =>
      t -> (Map("FORMAT" -> t.id.toString) ++ Option.when(coded(t))(Added.Codebook.define -> "1"))
    }.toMap

  /** Capacity of the float16 expert tile used without a trial (chosen, not measured). */
  inline val DefaultHalfTile = 64

  /** The row capacities a float16 expert tile can have, and the tile plans a layer's groups
    * may be given: one tile for all groups, or a narrow tile next to a wide one, which costs
    * one more launch.
    */
  val HalfTiles = Seq(32, DefaultHalfTile, 128)
  val HalfPlans: Seq[Seq[Int]] = HalfTiles.map(Seq(_)) ++ HalfTiles.tail.map(rows => Seq(HalfTiles.head, rows))

  /** The kernel that gathers the input rows of groups as float16, the kernel that mixes the
    * results of some expert slots, and the products indexed by the most rows a tile takes.
    */
  final case class HalfExperts[K](inputs: K, mix: K, byRows: Map[Int, K])
  def halfExperts[K](kernel: String => K): HalfExperts[K] =
    HalfExperts(kernel("experts_inputs"), kernel("experts_mix"), HalfTiles.map(rows => rows -> kernel(s"experts_$rows")).toMap)

  def groupedSingleton(tpe: GgmlType): Boolean = tpe == GgmlType.Q4_K || tpe == GgmlType.Q6_K

  def wide[K: ClassTag](kernel: String => K, stable: Boolean, experts: Boolean, extended: Boolean, added: Set[GgmlType]): Map[GgmlType, IntegerKernels[K]] =
    wideFormats(extended, added).map { (tpe, name) =>
      val byRows = IArray.tabulate(MaxRowsPerPass) { i =>
        val layout = if stable && i == 0 && groupedSingleton(tpe) then name.stripSuffix("_k") + "_groups" else name
        kernel(s"matmul_${layout}_i16_n${i + 1}")
      }
      val grouped = Option.when(experts && wideExpert(tpe, extended)) {
        Experts(kernel(s"matmul_${name}_i16_routed"), kernel(s"matmul_${name}_i16_grouped"))
      }
      tpe -> IntegerKernels(byRows, grouped)
    }

  def standard[K: ClassTag](kernel: String => K, stackedModule: Option[String => K], q4Singleton: Kernels.Q4SingleRow, added: Set[GgmlType]): Map[GgmlType, IntegerKernels[K]] =
    import Kernels.{Q4SingleRow, StackedRows}
    (TiledFormats ++ added ++ LowBitK).iterator.map { tpe =>
      val name = s"matmul_${symbol(tpe)}_i8"
      // There is one kernel for each number of input rows, and each is compiled for exactly that
      // many rows. The standard family keeps the earlier float32 one-row products (Q4_K and Q6_K).
      // The canonical one used by stable batching reduces in double. On a GPU without fast
      // float64 that cost 4 to 10 % of the speed (docs/internal/speed/every-model.md).
      val single = (tpe, q4Singleton) match
        case (GgmlType.Q4_K, Q4SingleRow.Stock) => "matmul_q4_stock_i8"
        case (GgmlType.Q6_K, Q4SingleRow.Stock) => "matmul_q6_stock_i8"
        case _                                  => name
      val byRows = IArray.tabulate(MaxRowsPerPass)(i => kernel(s"${if i == 0 then single else name}_n${i + 1}"))
      val singletonGroups = tpe match
        case GgmlType.Q4_K if q4Singleton == Q4SingleRow.Canonical => Some(kernel("matmul_q4_groups_i8_n1"))
        case GgmlType.Q6_K if q4Singleton == Q4SingleRow.Canonical => Some(kernel("matmul_q6_groups_i8_n1"))
        case _             => None
      // Q4_K, Q6_K, MXFP4 and Q4_0 also take several weight rows at once for two or more input
      // rows, where those kernels were compiled.
      val stacked = (tpe, stackedModule) match
        case (GgmlType.Q4_K | GgmlType.Q6_K | GgmlType.MXFP4 | GgmlType.Q4_0, Some(rows)) =>
          val body = name.stripSuffix("_i8").replace("_k", "") + "_stacked_i8"
          StackedRows.map(k => k -> IArray.tabulate(MaxRowsPerPass - 1)(i => rows(s"${body}_r${k}_n${i + 2}"))).toMap
        case _ => Map.empty[Int, IArray[K]]
      tpe -> IntegerKernels(byRows, Some(Experts(kernel(s"${single}_routed"), kernel(s"${single}_grouped"))), singletonGroups, stacked)
    }.toMap

  /** Routed and grouped products use the same codes as the dense rows. */
  final case class Experts[K](routed: K, grouped: K)
  final case class IntegerKernels[K](byRows: IArray[K], experts: Option[Experts[K]] = None, singletonGroups: Option[K] = None,
                                     stacked: Map[Int, IArray[K]] = Map.empty[Int, IArray[K]]):
    def forRows(rows: Int): K = forRows(rows, 1)

    /** The kernel that takes `stack` weight rows at once for `rows` input rows. One input row always
      * has the kernel that takes one weight row at a time.
      */
    def forRows(rows: Int, stack: Int): K =
      require(rows >= 1 && rows <= MaxRowsPerPass, s"integer kernel needs 1 to $MaxRowsPerPass rows, got $rows")
      if stack == 1 || rows == 1 then byRows(rows - 1)
      else stacked(stack)(rows - 2)
