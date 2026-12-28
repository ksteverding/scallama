package scallama.cuda

import scallama.cuda.CudaBackend.DevWeight
import scallama.cuda.Kernels.blocks
import scallama.gguf.GgmlType
import scala.collection.mutable

/** Tensor-core products for a batch. Their blocks bring weights and quantized inputs into shared
  * memory while they multiply, without laying out the inputs first (`to_tiles`). Q8_0 weights use
  * the shapes of `CrewTiles`; the other formats use `AsyncTiles`.
  *
  * @param kernel   the kernels of `tensor.cu` by name, on a card that can copy while it multiplies
  * @param compiled whether the kernels of a format are among them
  */
private final class DirectTiles(val driver: Driver)(kernel: Option[String => driver.Kernel], compiled: GgmlType => Boolean):
  val asyncTiles: Map[GgmlType, AsyncTiles[driver.Kernel]] =
    kernel.fold(Map.empty)(named => AsyncTiles.Formats.collect { case (tpe, name) if compiled(tpe) => tpe -> AsyncTiles.load(name)(named) })

  private val crews: Map[CrewTiles.Crew, driver.Kernel] =
    kernel.fold(Map.empty)(named => CrewTiles.Crew.values.map(crew => crew -> named(crew.kernel).sharing(driver.sharedMemory)).toMap)
  private val shapes = mutable.HashMap.empty[CrewTiles.Product, CrewTiles.Shape]

  /** Whether weights of `tpe` with `cols` columns have such tiles. */
  def takes(tpe: GgmlType, cols: Int): Boolean = asyncTiles.contains(tpe) || (crews.nonEmpty && CrewTiles.takes(tpe, cols))

  /** `out = input · wᵀ` for `n` rows. */
  def launch(w: DevWeight, input: Products.Quantized, out: DevPtr, n: Int): Unit = asyncTiles.get(w.tpe) match
    case Some(tiles) =>
      val tile = tiles.forShape(w.rows, n, driver.multiprocessors)
      tile.kernel.launch(blocks(w.rows, tile.bm), blocks(n, tile.bn), tile.threads)(w.ptr, input.values, input.scales, out, w.rows, w.cols, n)
    case None =>
      val product = CrewTiles.Product(w.rows, w.cols, blocks(n, CrewTiles.InputRows), aligned = w.ptr.address % 16 == 0)
      launch(shapes.getOrElseUpdate(product, CrewTiles.shape(product, driver.multiprocessors, driver.sharedMemory)), w, input, out, n)

  /** The same in blocks of a given shape. */
  private[cuda] def launch(s: CrewTiles.Shape, w: DevWeight, input: Products.Quantized, out: DevPtr, n: Int): Unit =
    require(w.ptr.address % 4 == 0, "the blocks for Q8_0 read weights in words of four bytes")
    crews(s.crew).launch(s.down, s.splits, s.threads, shared = s.shared)(
      w.ptr, input.values, input.scales, out, w.rows, w.cols, n, s.rows, s.wide, s.ahead, s.bringers, s.openers, s.doublings)
