package scallama.cuda

import scallama.cuda.Kernels.{blocks, Warp}
import scallama.gguf.GgmlType

/** How a product of Q8_0 weights with the rows of a batch is split among the blocks and warps of `q8_crew.cuh`.
  *
  * Inside a block, some warps bring the inputs, some bring and unpack the weights, and the
  * other warps only multiply. A block reads each weight once for all its inputs. So a short
  * batch uses one row of blocks, tall enough that every multiprocessor has one block. A
  * longer batch is split among several rows of blocks, which read the weights again. This
  * code chooses the shape for a product from its size and the card's multiprocessors; all
  * shapes give the same sums.
  */
private object Q8TileShapes:
  /** Weight rows and input rows of one tensor-core product, and the columns of one block step. */
  inline val WeightRows = 16
  inline val InputRows  = 8
  private inline val StepCols = 64

  def takes(tpe: GgmlType, cols: Int): Boolean = tpe == GgmlType.Q8_0 && cols % StepCols == 0

  /** `rows` x `cols` weights by `eights` times `InputRows` inputs.
    *
    * @param aligned whether the weights begin at a multiple of 16 bytes
    */
  final case class Product(rows: Int, cols: Int, eights: Int, aligned: Boolean)

  /** The kernels, indexed by how many tiles of `WeightRows` a warp multiplies with up to four tiles of `InputRows`.
    *
    * @param warps the most warps a block can have with the registers each warp takes, as `q8_crew.cuh` is compiled
    */
  enum TileCount(val tiles: Int, val warps: Int):
    case One   extends TileCount(1, 22)
    case Two   extends TileCount(2, 16)
    case Three extends TileCount(3, 20)
    val kernel: String = s"crew_q8_0_${tiles}x4"

  /** The warps of a block that bring the inputs, and those that bring and unpack the weights. */
  private final case class Helpers(bringers: Int, openers: Int)
  private val Helping = Seq(Helpers(1, 3), Helpers(2, 4))

  /** A grid of `down` blocks of `tall` tiles of weight rows each, by `splits` blocks of
    * `eights` tiles of input rows each.
    *
    * @param ahead  for how many steps the inputs lie in shared memory: 2 or 3
    * @param shared the bytes of shared memory of a block
    */
  final case class Shape(crew: TileCount, tall: Int, down: Int, eights: Int, splits: Int, bringers: Int, openers: Int, ahead: Int, shared: Int):
    /** The number of multiplying warps side by side along the inputs. */
    val wide: Int       = blocks(eights, 4)
    val warps: Int      = tall / crew.tiles * wide + bringers + openers
    def threads: Int    = warps * Warp
    def rows: Int       = tall * WeightRows
    def doublings: Int  = Q8TileShapes.doublings(tall)

  /** A short block asks for 256 columns of a weight row at once. A taller block has the same
    * amount in flight with 128 columns.
    */
  private def doublings(tall: Int): Int = if tall <= 2 then 2 else 1

  /** The shape estimated to be fastest on a card with `multiprocessors` multiprocessors and
    * `room` bytes of shared memory for a block.
    */
  def shape(p: Product, multiprocessors: Int, room: Int): Shape = shapes(p, multiprocessors, room).minBy(clocks(p, _, multiprocessors, room))

  /** The shapes to choose from. For every way to split the inputs, it keeps the shortest blocks that finish in the
    * fewest turns of all multiprocessors, or in one turn more. It also keeps the shortest blocks there are.
    */
  def shapes(p: Product, multiprocessors: Int, room: Int): Seq[Shape] =
    val tiles  = blocks(p.rows, WeightRows)
    val splits = (1 to p.eights).filter(s => s == 1 || blocks(p.eights, s) < blocks(p.eights, s - 1))
    def of(splits: Seq[Int], tall: Int => Int): Seq[Shape] =
      for s <- splits; crew <- TileCount.values.toSeq; helpers <- Helping; shape <- fitting(p, crew, helpers, tall(s), s, room) yield shape
    def turns(t: Int) = of(splits.takeWhile(_ <= t * multiprocessors), s => blocks(tiles, t * multiprocessors / s))
    val fewest = Iterator.from(1).find(turns(_).nonEmpty).get
    turns(fewest) ++ turns(fewest + 1) ++ of(splits.take(1), _ => 1) ++ of(splits.take(1), _ => 2)

  /** Blocks of at least `least` tiles of weight rows, if they fit the registers and the shared memory. */
  private def fitting(p: Product, crew: TileCount, helpers: Helpers, least: Int, splits: Int, room: Int): Option[Shape] =
    val tall   = blocks(least, crew.tiles) * crew.tiles
    val eights = blocks(p.eights, splits)
    // Each row has two places for the weights as they are stored and two places for the unpacked weights.
    // The stored places take one more 16-byte piece where not every row begins at the start of a 16-byte piece.
    val pieces = blocks((StepCols + 4) << doublings(tall), 16) + (if p.aligned && p.cols % 256 == 0 then 0 else 1)
    def shared(ahead: Int) = tall * WeightRows * 2 * (16 * pieces + StepCols + 8) + ahead * eights * InputRows * (StepCols + 8)
    Seq(3, 2).find(shared(_) <= room)
      .map(ahead => Shape(crew, tall, blocks(blocks(p.rows, WeightRows), tall), eights, splits, helpers.bringers, helpers.openers, ahead, shared(ahead)))
      .filter(_.warps <= crew.warps)

  /** About how many clocks the product takes, from what thousands of shapes took on an RTX 4080 SUPER
    * (`research/experiments/engines/crew_shapes.cu`).
    */
  private def clocks(p: Product, s: Shape, multiprocessors: Int, room: Int): Double =
    val (tall, eights, tiles) = (s.tall.toDouble, s.eights.toDouble, s.crew.tiles)
    // What a multiprocessor has to do for a step of a block, and how long a block waits for the slowest of its warps.
    val work = 139 * tall + 40 * eights + (7.6 + 8.7 / tiles) * tall * eights
    val wait = 49 + (192.0 * tiles * blocks(s.eights, s.wide)).max(1036 * tall / s.openers).max(136 * eights / s.bringers)
    val all  = s.down * s.splits
    val held = (s.crew.warps / s.warps).min(room / s.shared).min(blocks(all, multiprocessors)).max(1)
    val computing = p.cols / StepCols * (blocks(all, multiprocessors * held) * wait).max(blocks(all, multiprocessors) * work)
    // The card's memory supplies about three bytes per clock and multiprocessor, and a sixth
    // less where 128 columns are asked for at once.
    val reading = s.splits * (p.rows.toLong * p.cols * 34 / 32) / (3.0 * multiprocessors) * (if s.doublings == 2 then 1.0 else 1.17)
    computing.max(reading) + 0.12 * computing.min(reading)
