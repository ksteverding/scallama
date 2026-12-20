package scallama.cuda

import scallama.gguf.GgmlType
import scala.reflect.ClassTag

/** Entry points for integer projections by weight format and input count.
  * Stable Q4_K and Q6_K singletons use the same FP64 reduction tree
  * for every number of warps assigned to a weight row.
  */
private[cuda] object KernelRows:
  val MaxRowsPerPass = 8 // NMAX in kernels.cu

  // All integer formats have one- to eight-row kernels. Only a subset
  // has both batch layouts in tensor.cu.
  val TiledFormats = Set(GgmlType.MXFP4, GgmlType.Q4_0, GgmlType.Q8_0, GgmlType.Q2_0,
    GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K)
  val LowBitK = Set(GgmlType.Q2_K, GgmlType.Q3_K)
  def symbol(tpe: GgmlType): String = tpe.toString.toLowerCase(java.util.Locale.ROOT)

  val WideFormats: Map[GgmlType, String] = Map(
    GgmlType.Q4_K -> "q4_k", GgmlType.Q6_K -> "q6_k", GgmlType.Q8_0 -> "q8_0", GgmlType.Q4_0 -> "q4_0",
  )

  val ExtendedWideFormats: Map[GgmlType, String] = WideFormats + (GgmlType.Q5_K -> "q5_k")

  val ExtendedWideExpertFormats: Set[GgmlType] = Set(GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.Q8_0)

  val BaseWideTileFormats: Set[GgmlType] = Set(GgmlType.Q4_K, GgmlType.Q4_0, GgmlType.Q6_K)

  def wideTileFormats(extended: Boolean): Set[GgmlType] =
    if extended then ExtendedWideFormats.keySet else BaseWideTileFormats

  def few[K: ClassTag](kernel: String => K, name: String): Kernels.FewRows[K] =
    Kernels.FewRows(Kernels.TileInputTiles.map(n => kernel(if n == 1 then name else s"${name}_t$n")))

  def wideGroups[K: ClassTag](kernel: String => K, extended: Boolean = false): Map[GgmlType, Kernels.FewRows[K]] =
    val formats = if extended then ExtendedWideFormats else WideFormats
    val allowed: GgmlType => Boolean = if extended then ExtendedWideExpertFormats else groupedSingleton
    formats.filter((t, _) => allowed(t)).map { (t, name) => t -> few(kernel, s"few_${name}_i16_grouped") }

  // Gemma 4 12B's Q6_K rows take the tiles too: eight requests together
  // made 190 tokens/s against 156 on an RTX A4000 (docs/performance.md).
  // Q5_K and Q8_0 tiles participate only for Gemma 4 with routed experts (extended).
  def wideTiles[K: ClassTag](kernel: String => K, extended: Boolean = false): Map[GgmlType, Kernels.FewRows[K]] =
    val formats = if extended then ExtendedWideFormats else WideFormats
    wideTileFormats(extended).iterator.map(t => t -> few(kernel, s"few_${formats(t)}_i16")).toMap

  def groupedSingleton(tpe: GgmlType): Boolean = tpe == GgmlType.Q4_K || tpe == GgmlType.Q6_K

  def wide[K: ClassTag](kernel: String => K, stable: Boolean, experts: Boolean, extended: Boolean = false): Map[GgmlType, IntegerKernels[K]] =
    val formats = if extended then ExtendedWideFormats else WideFormats
    val expertAllowed: GgmlType => Boolean = if extended then ExtendedWideExpertFormats else groupedSingleton
    formats.map { (tpe, name) =>
      val byRows = IArray.tabulate(MaxRowsPerPass) { i =>
        val layout = if stable && i == 0 && groupedSingleton(tpe) then name.stripSuffix("_k") + "_groups" else name
        kernel(s"matmul_${layout}_i16_n${i + 1}")
      }
      val grouped = Option.when(experts && expertAllowed(tpe)) {
        Experts(kernel(s"matmul_${name}_i16_routed"), kernel(s"matmul_${name}_i16_grouped"))
      }
      tpe -> IntegerKernels(byRows, grouped)
    }

  def standard[K: ClassTag](kernel: String => K, stackedModule: Option[String => K], q4Singleton: Kernels.Q4Singleton): Map[GgmlType, IntegerKernels[K]] =
    import Kernels.{Q4Singleton, StackedRows}
    (TiledFormats ++ LowBitK).iterator.map { tpe =>
      val name = s"matmul_${symbol(tpe)}_i8"
      // One kernel per number of input rows, each compiled for exactly that many.
      // The standard family keeps the float32 one-row products of before (Q4_K and Q6_K);
      // the canonical one of stable batching reduces in double, which costs a GPU without
      // fast float64 a tenth and more of a token (docs/performance.md, 21 November 2026).
      val single = (tpe, q4Singleton) match
        case (GgmlType.Q4_K, Q4Singleton.Stock) => "matmul_q4_stock_i8"
        case (GgmlType.Q6_K, Q4Singleton.Stock) => "matmul_q6_stock_i8"
        case _                                  => name
      val byRows = IArray.tabulate(MaxRowsPerPass)(i => kernel(s"${if i == 0 then single else name}_n${i + 1}"))
      val singletonGroups = tpe match
        case GgmlType.Q4_K if q4Singleton == Q4Singleton.Canonical => Some(kernel("matmul_q4_groups_i8_n1"))
        case GgmlType.Q6_K if q4Singleton == Q4Singleton.Canonical => Some(kernel("matmul_q6_groups_i8_n1"))
        case _             => None
      // Q4_K and Q6_K also take several weight rows at once for two input rows and more,
      // where those kernels were compiled.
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

    /** The kernel that takes `stack` weight rows at once for `rows` input rows (two or more). */
    def forRows(rows: Int, stack: Int): K =
      require(rows >= 1 && rows <= MaxRowsPerPass, s"integer kernel needs 1 to $MaxRowsPerPass rows, got $rows")
      if stack == 1 || rows == 1 then byRows(rows - 1)
      else stacked(stack)(rows - 2)
