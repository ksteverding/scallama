package scallama.cuda

import java.security.MessageDigest
import java.util.HexFormat
import scala.collection.mutable

/** Product calibration depends on the compiled images that the driver actually accepted. A
  * source-only header move or an unrelated attention module can leave those images identical. A
  * PTX fallback and a different cubin get distinct keys.
  */
private[cuda] final class EncoderImages:
  private val modules = mutable.TreeMap.empty[String, String]
  def loaded(file: String, code: KernelCode): Unit =
    if EncoderImages.Products(file) then
      modules(file) = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(code.bytes))

  def key: String = Kept.key(modules.iterator.map((file, hash) => s"$file=$hash").toSeq*)

private[cuda] object EncoderImages:
  private val Products = Set("kernels.cu", "rows_stacked.cu", "tensor.cu")
  /** The values of `SCALLAMA_ENCODER_COSTS`: the compiled images' own costs, or a set kept for a replay. */
  val CostWays = Array("images", "round4", "round6")

  /** The part of the encoder's key that comes from the row products' settings: warps, tiles, the
    * warps of a tile and float16 rows.
    */
  def rows(warps: Option[Int], tiles: Option[Int], tileWarps: Option[Int], half: Option[Boolean]): String =
    s"rows=${Seq(warps, tiles, tileWarps, half).map(_.fold("-")(_.toString)).mkString(",")}"

  final class Keys(driver: Driver, kernels: Kernels, exact: Boolean, gemmMinBatch: Int, rowWarps: Option[Int], rowTiles: Option[Int], halfRows: Option[Boolean]):
    val warps = rowWarps.orElse(sys.env.get("SCALLAMA_ROW_WARPS").flatMap(_.toIntOption)).map(Math.clamp(_, 1, RowSharing.MostWarps))
    val tiles = rowTiles.orElse(sys.env.get("SCALLAMA_ROW_TILES").flatMap(_.toIntOption))
    val half = Overrides.halfRows(halfRows)
    val tileWarps = sys.env.get("SCALLAMA_ROW_TILE_WARPS").flatMap(_.toIntOption)
    private val MeasuredAs = 2
    private def key(program: String) = Seq(driver.card, driver.computeCapability, Nvrtc.version, program, exact,
      gemmMinBatch, MeasuredAs, s"q4=${kernels.q4Singleton.key}").mkString("|")
    // Gemma 4 12B, Qwen4, and Gemma 4 or Qwen3.5 MoE share the wide kernels but compare different routes.
    val source = KernelCache.decoderKey(key(kernels.sources), kernels.scoreCap) +
      (if kernels.extendedWide then "|wide gemma4 experts" else if kernels.wideExperts then "|wide experts" else "")
    def remembered(kept: Kept, encoder: Boolean, packed: Boolean, blas: Option[Cublas], throttled: Boolean): Remembered =
      if !encoder then
        // A plan timed with cuBLAS can drop the tiled kernels at a small batch. A plan timed
        // without cuBLAS has no samples for the float16 route.
        Remembered(kept, s"$source|q8=$packed|cuBLAS=${blas.map(_.version)}")
      else
        val costs = Overrides.named("encoder_costs", None, CostWays)(identity)
        val name = costs match
          // Expanded-source hashes of b9bfd90 and 4b51817, used only for explicit replay.
          case Some("round4") => s"${key("056bf4430019393c6a6f5300995cebd4")}|encoder"
          case Some("round6") => s"${key("d70c39f1c32bf89adb395ccf937e3fde")}|encoder"
          case _ => s"${key(kernels.encoderImages.key)}|encoder images|cuBLAS=${blas.map(_.version)}|throttled=$throttled|${rows(warps, tiles, tileWarps, half)}"
        costs.filter(_.startsWith("round")).foreach { tag =>
          val saved = kept.text("measured", Kept.key(name)).isDefined
          Console.err.println(s"encoder $tag calibration cache present=$saved")
        }
        Remembered(kept, name)
