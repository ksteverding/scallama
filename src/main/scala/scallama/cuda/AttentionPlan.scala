package scallama.cuda

import scallama.backend.Heads
import scallama.cuda.Calibration.{GivenUpAt, Scatter}

/** The fastest way to compute attention on the float16 KV cache, for a given number of rows and
  * positions.
  *
  * There are three ways. The row kernel reads each key once and cuts the positions into
  * slices, so one row occupies the whole device. It is the way for the token being decoded.
  * The batch kernel has one warp for a tile of rows of a head, and it never writes the scores
  * to memory. It is the way for a prompt. The batched products of cuBLAS, with a softmax
  * between them, handle other head widths. They can beat the batch kernel for a few rows on
  * a long context, where the batch kernel has few blocks and each block reads everything.
  * Which way takes over from the others depends on the device and the heads, so the engine
  * measures it when a model has been loaded.
  */
private object AttentionPlan:
  /** The ways, in the order in which they become faster as the number of rows grows. */
  enum Way(val described: String, val name: String):
    case Rows extends Way("row by row", "rows")
    case Products extends Way("batched products", "products")
    case Kernel extends Way("one kernel", "kernel")

  /** `way` for up to `rows` rows on up to `reach` positions. */
  final case class Cell(rows: Int, reach: Int, way: Way)

  /** How the batch kernel uses blocks from `reach` positions on.
    *
    * It uses blocks of `tiles` tiles of rows of one query head (`Attention.headBlock`). If
    * `tiles` is 0, it uses its usual blocks. If `tiles` is `FewerHeads`, it uses blocks of its
    * usual rows with fewer query heads (`Attention.fewerHeads`).
    */
  final case class HeadBlocks(reach: Int, tiles: Int)

  /** The way for every number of rows and positions.
    *
    * A number of rows or positions between measured sizes gets the cell of the next measured
    * size up, or the cell of the largest measured size.
    *
    * @param blocks the block shape in which the batch kernel was measured to be fastest, for
    *               each number of positions it was measured on; empty where the usual block
    *               is the fastest throughout
    * @param wide   the prompt-batch route chosen for `D = 256` heads (`WideBatch.Choice`), if
    *               it is faster than the 8-row wide kernel
    */
  final case class Plan(cells: Seq[Cell], blocks: Seq[HeadBlocks] = Nil, wide: Option[WideBatch.Choice] = None):
    // During a call, every attention layer looks up a column. Keep the cells in file order
    // for writing, and sort the lookup table only once.
    private val columns = cells.groupBy(_.reach).toVector.sortBy(_._1).map((at, column) => at -> column.sortBy(_.rows))
    private val shapes  = blocks.sortBy(_.reach)

    def way(rows: Int, reach: Int): Option[Way] =
      columns.find(_._1 >= reach).orElse(columns.lastOption).map { (_, column) =>
        column.find(_.rows >= rows).getOrElse(column.last).way
      }

    /** The number of tiles of rows of one query head in a block for a span that ends at `reach`
      * positions. It is the value measured at the largest measured number of positions that is
      * at most `reach`. A value of 0 means the usual block.
      */
    def headTiles(reach: Int): Int = shapes.takeWhile(_.reach <= reach).lastOption.fold(0)(_.tiles)

    /** As a line of text, to be kept between runs. */
    def written: String =
      (cells.map(cell => s"${cell.rows}:${cell.reach}:${cell.way.name}") ++ blocks.map(b => s"$BlocksWritten${b.reach}:${b.tiles}") ++ wide.map(_.written)).mkString(",")

    /** The plan in words.
      *
      * For each number of positions, it lists the ways by number of rows. Neighbours with the
      * same way are joined. Numbers of positions with the same answer are joined too.
      */
    def described: String =
      val byReach = columns.map { (at, column) =>
        val joined = column.foldRight(List.empty[Cell])((cell, rest) => if rest.headOption.exists(_.way == cell.way) then rest else cell :: rest)
        at -> joined.init.map(c => s"${c.way.described} up to ${c.rows} row${if c.rows == 1 then "" else "s"}").appended(s"${joined.last.way.described}${if joined.sizeIs > 1 then " beyond" else ""}").mkString(", ")
      }
      val joined = byReach.foldRight(List.empty[(Int, String)])((entry, rest) => if rest.headOption.exists(_(1) == entry(1)) then rest else entry :: rest)
      val ways = if joined.sizeIs == 1 then joined.head(1)
        else joined.init.map((at, text) => s"on up to $at positions $text").appended(s"beyond ${joined.last(1)}").mkString("; ")
      val kept = shapes.foldLeft(List.empty[HeadBlocks])((seen, b) => if seen.headOption.fold(b.tiles == 0)(_.tiles == b.tiles) then seen else b :: seen).reverse
      val said = kept.map(b => s"from ${b.reach} positions ${if b.tiles == 0 then "its usual blocks" else if b.tiles == FewerHeads then "blocks of its usual rows and fewer heads" else s"blocks of ${b.tiles} tiles of one head"}")
      val withBlocks = if said.isEmpty then ways else s"$ways; the kernel ${said.mkString(", ")}"
      wide.fold(withBlocks)(w => s"$withBlocks; wide batches ${w.described}")

  object Plan:
    /** The plan that `written` wrote, if the text holds one. */
    def read(text: String): Option[Plan] =
      val parts              = text.split(',').toSeq
      val (wideRaw, rest)    = parts.partition(_.startsWith(WideBatch.WrittenPrefix))
      val (shaped, ways)     = rest.partition(_.startsWith(BlocksWritten))
      val wideChoices        = wideRaw.map(WideBatch.Choice.read)
      val blocks = shaped.map(_.stripPrefix(BlocksWritten).split(':') match
        case Array(reach, tiles) => for r <- reach.toIntOption; t <- tiles.toIntOption if t >= 0 || t == FewerHeads yield HeadBlocks(r, t)
        case _                   => None)
      val cells = ways.map(_.split(':') match
        case Array(rows, reach, way) => for r <- rows.toIntOption; p <- reach.toIntOption; w <- Way.values.find(_.name == way) yield Cell(r, p, w)
        case _                       => None)
      Option.when(cells.nonEmpty && wideRaw.sizeIs <= 1 && (cells ++ blocks ++ wideChoices).forall(_.isDefined))(
        Plan(cells.flatten, blocks.flatten, wideChoices.flatten.headOption))

  private val BlocksWritten = "tiles:"

  /** The key under which a plan is kept: `attention-v7` followed by these heads, reach and
    * most rows. A plan kept under another key is measured again.
    */
  def key(shape: Heads, reach: Int, mostRows: Int): String =
    s"attention-v7 ${shape.heads} ${shape.kvHeads} ${shape.headDim} ${shape.window} $reach $mostRows"

  /** The numbers of tiles of rows of one query head that a block is tried with, in addition to
    * the usual block.
    */
  val HeadTiles: Seq[Int] = Seq(12, 4)

  /** A value used in place of a number of tiles: a block with the usual tiles of rows and
    * fewer of its query heads, with four warps to a block. Its rows are the usual rows, so
    * this shape gives the bits of the usual block under a window too, where the blocks of one head are not
    * used.
    */
  val FewerHeads: Int = -Attention.FewerWarps // A negative count distinguishes warps from tiles in a saved plan.

  /** The block shapes that are tried against the usual block. */
  val Shapes: Seq[Int] = HeadTiles :+ FewerHeads

  /** The largest number of positions at which the block shapes are timed.
    *
    * A shape that is faster there stays faster beyond that. On an RTX A4000 with 40 heads on 8
    * of 128, 1,024 rows in blocks of 12 tiles were 1.18 times as fast at 8,192 positions and
    * 1.2 to 1.3 times as fast at 16,384. Timings at 16,384 positions would take most of the
    * time of the trial.
    */
  private[cuda] val BlockTrialReach = 8192
  private[cuda] val BlockRuns       = 2

  /** Picks the fastest wide prompt-batch route among `candidates` if it beats the 8-row wide
    * kernel (`WideBatch.Route.Wide8`) by more than `Scatter`; otherwise returns `None`.
    */
  def wideRoute(plan: Plan, mostRows: Int, mostReach: Int, candidates: Seq[WideBatch.Choice])(
      time: (WideBatch.Choice, Int) => Option[Double],
  ): Option[WideBatch.Choice] =
    val reach = Math.min(mostReach, BlockTrialReach)
    if candidates.isEmpty || mostRows < WideBatch.MinRows || reach < mostRows || !plan.way(mostRows, reach).contains(Way.Kernel) then None
    else
      val timed = candidates.flatMap(choice => time(choice, reach).map(choice -> _))
      for
        best  <- timed.minByOption(_(1))
        usual <- time(WideBatch.Choice(WideBatch.Route.Wide8, sliced = false), reach)
        if best(1) * (1 + Scatter) < usual
      yield best(0)

  /** The fastest block shape for the batch kernel for `mostRows` rows. It is timed at the
    * positions of the ladder and at the largest one (`BlockTrialReach` at most), from
    * `mostRows` positions on, where `plan` has the batch kernel for those rows.
    *
    * It is the usual block unless another shape is clearly faster. Among those that are, the
    * usual rows with fewer heads are taken if none is clearly faster than they are, else the
    * fastest blocks of one query head. The answer depends on the card: on an RTX
    * A4000, 12 tiles are fastest from 4,096 positions (1.10 times as fast, and 1.18 times as
    * fast at 8,192); on an RTX 4080, 4 tiles are fastest at every length (1.26 times as fast,
    * where 12 tiles give 1.04). Under a window that cuts, only the usual rows with fewer
    * heads differ from the usual block: on an RTX 4090 with 32 heads on 2 of 128, four heads
    * to a block in place of eight are 1.22 times as fast. The result is empty where the usual
    * block is the answer throughout.
    *
    * @param time seconds that `mostRows` rows ending at that many positions take in blocks of
    *             that many tiles of one head (0: the usual blocks), or `None` where there are
    *             none
    */
  def headBlocks(plan: Plan, mostRows: Int, mostReach: Int)(time: (Int, Int) => Option[Double]): Seq[HeadBlocks] =
    val top     = Math.min(mostReach, BlockTrialReach)
    val reaches = (ReachLadder.takeWhile(_ < top) :+ top).filter(reach => reach >= mostRows && plan.way(mostRows, reach).contains(Way.Kernel))
    val found   = reaches.map { reach =>
      val shaped = Shapes.flatMap(tiles => time(tiles, reach).map(tiles -> _))
      // The usual rows with fewer heads work for every row. The blocks of one head work only
      // for rows that no window cuts (a ring of a window holds few positions, whatever was read
      // before). So the usual rows with fewer heads are the choice wherever no other shape is
      // clearly faster than they are.
      val ahead  = for best <- shaped.minByOption(_(1)); usual <- time(0, reach) if best(1) * (1 + Scatter) < usual yield
        shaped.collectFirst { case (FewerHeads, seconds) if seconds <= best(1) * (1 + Scatter) => FewerHeads }.getOrElse(best(0))
      HeadBlocks(reach, ahead.getOrElse(0))
    }
    if found.forall(_.tiles == 0) then Nil else found

  /** The same as `headBlocks`, timed with a clock. */
  def blockTrial(plan: Plan, mostRows: Int, mostReach: Int, timer: Trials.Timer)(launch: (Int, Int) => Option[() => Unit]): Plan =
    plan.copy(blocks = headBlocks(plan, mostRows, mostReach)((tiles, reach) => launch(tiles, reach).map(run => timer.seconds(run(), runs = BlockRuns))))

  type Sample = (Way, Int, Int) => Option[() => Unit]
  private val TrialRuns = 3

  /** Runs `measure`, but warms each way that is available on its first sample, for these
    * heads, across both ladders.
    */
  def trial(mostRows: Int, mostReach: Int, timer: Trials.Timer)(sample: Sample): Plan =
    val warmed = scala.collection.mutable.Set.empty[Way]
    measure((way, rows, reach) => sample(way, rows, reach).map { launch =>
      if warmed.add(way) then timer.warmAttention(launch())
      timer.seconds(launch(), runs = TrialRuns)
    }, mostRows, mostReach)

  /** The numbers of rows and positions that are tried. */
  val RowLadder: IArray[Int]   = IArray(1, 2, 4, 8, 16, 64, 256, 1024)
  val ReachLadder: IArray[Int] = IArray(256, 1024, 4096, 16384)

  /** Times every way at the rows and positions of the ladders and keeps the fastest way for
    * each size. Where no other way is clearly faster, it keeps the way of the size below: the
    * size with fewer rows at the same positions, or, for the fewest rows, the size with the
    * same rows at fewer positions. (On an RTX 4090 with 16 heads on 8 of 128, one row on
    * 1,024 positions is level between two ways, 15.5 microseconds against 15.9, but while serving
    * one way is faster by a tenth of a token. Without a size below, one first start in eight
    * kept the slower way.)
    *
    * @param time      seconds that a span of that many rows ending at that many positions
    *                  takes by a way, or `None` where the way does not exist for that many
    *                  rows or more
    * @param mostRows  the most rows a span has
    * @param mostReach the most positions there are
    */
  def measure(time: (Way, Int, Int) => Option[Double], mostRows: Int, mostReach: Int): Plan =
    val reaches = ReachLadder.takeWhile(_ < mostReach) :+ mostReach
    Plan(reaches.foldLeft(Vector.empty[Vector[Cell]]) { (columns, reach) =>
      final case class Walk(trying: Seq[Way], cells: Vector[Cell])
      columns :+ RowLadder.takeWhile(rows => rows <= mostRows && rows <= reach).foldLeft(Walk(Way.values.toSeq, Vector.empty)) { (walk, rows) =>
        walk.trying match
          // With one way left there is nothing to compare, so that way takes the rest of the ladder.
          case Seq(alone) if walk.cells.nonEmpty => walk.copy(cells = walk.cells :+ Cell(rows, reach, alone))
          case _ =>
            val timed = walk.trying.flatMap(way => time(way, rows, reach).map(way -> _))
            timed.minByOption(_(1)).fold(walk) { best =>
              def behind(seconds: Double, way: Way) = timed.exists((other, less) => other.ordinal > way.ordinal && seconds > less * GivenUpAt)
              // Timings vary: the way of the size below stays unless another way is clearly faster.
              val below   = walk.cells.lastOption.orElse(columns.lastOption.flatMap(_.find(_.rows == rows)))
              val staying = below.flatMap(last => timed.find(_(0) == last.way)).filter(_(1) <= best(1) * (1 + Scatter))
              // A way that does not exist for this many rows does not exist for more rows either.
              Walk(timed.collect { case (way, seconds) if !behind(seconds, way) => way }, walk.cells :+ Cell(rows, reach, staying.getOrElse(best)(0)))
            }
      }.cells
    }.flatten)
