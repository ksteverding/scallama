package scallama.cuda

import scallama.gguf.GgmlType

/** Double-buffered cp.async tensor-core tiles for block formats (MXFP4, Q4_0, IQ4_NL, Q6_K,
  * Q2_0). They read quantized inputs directly without `to_tiles`.
  */
private final case class AsyncTiles[K](small: AsyncTiles.Tile[K], medium: AsyncTiles.Tile[K], large: AsyncTiles.Tile[K]):
  import AsyncTiles.Tile

  /** Every tile shape of this format, for direct kernel tests. */
  def all: Seq[Tile[K]] = Seq(small, medium, large)

  /** Picks the tile shape that fills `multiprocessors` with little left over in its last tiles.
    * It picks `128 x 128` (2 blocks/SM) once the grid covers at least 3/4 of the SMs and `n >= 256`,
    * or at `n >= 128` when the grid fills all 2 resident blocks per SM.
    * It picks `64 x 32` (4 blocks/SM) for `n <= 32`, or for `n <= 64` when `64 x 64` fills under
    * 1.5 blocks/SM. It picks `64 x 64` (4 blocks/SM) in between and for small matrices.
    */
  def forShape(rows: Int, n: Int, multiprocessors: Int): Tile[K] =
    require(rows >= 1 && n >= 1, s"async tile needs positive shape, got $rows x $n")
    val sms = multiprocessors.max(1)
    val largeGrid = Kernels.blocks(rows, large.bm).toLong * Kernels.blocks(n, large.bn)
    if (n >= 256 && largeGrid * 4 >= sms * 3L) || (n >= 128 && largeGrid >= sms * 2L) then large
    else if n <= 32 || (n <= 64 && Kernels.blocks(rows, medium.bm).toLong * 2 < sms * 3L) then small
    else medium

private object AsyncTiles:
  final case class Shape(suffix: String, bm: Int, bn: Int, threads: Int)
  final case class Tile[K](kernel: K, bm: Int, bn: Int, threads: Int)

  /** Formats with double-buffered cp.async tiles in `tensor.cu`, and their entry-point prefixes. */
  val Formats: Map[GgmlType, String] = Map(
    GgmlType.MXFP4 -> "async_mxfp4",
    GgmlType.Q4_0  -> "async_q4_0",
    GgmlType.IQ4_NL -> "async_iq4_nl",
    GgmlType.Q6_K  -> "async_q6_k",
    GgmlType.Q2_0  -> "async_q2_0",
  )

  /** Tile shapes instantiated by `ASYNC_NIB_ENTRY` and `ASYNC_ENTRY` in `tensor.cu`. */
  val Shapes: Seq[Shape] = Seq(Shape("64x32", 64, 32, 128), Shape("64x64", 64, 64, 128), Shape("128x128", 128, 128, 256))

  def load[K](prefix: String)(resolve: String => K): AsyncTiles[K] =
    val tiles = Shapes.map(s => Tile(resolve(s"${prefix}_${s.suffix}"), s.bm, s.bn, s.threads))
    AsyncTiles(tiles(0), tiles(1), tiles(2))
