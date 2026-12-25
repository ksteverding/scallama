package scallama.cuda

import scallama.backend.Heads

/** Which way of computing float16-cache attention is the fastest, for how many rows on how
  * many positions.
  *
  * There are three ways. The kernel that takes a row at a time reads each key once and cuts
  * the positions into slices, so that one row occupies the whole device: the way for the
  * token being decoded. The kernel that does a batch at once has a warp for a tile of rows of
  * a head and never writes the scores to memory: the way for a prompt. The batched products
  * of cuBLAS with a softmax between them handle other head widths and can beat the batch kernel for a
  * few rows on a long context, where that kernel has few blocks and each reads everything.
  * Where one takes over from the other depends on the device and on the heads, so it is
  * measured when a model has been loaded.
  */
private object AttentionPlan:
  /** The ways, in the order in which they gain as the rows grow. */
  enum Way(val described: String, val name: String):
    case Rows extends Way("row by row", "rows")
    case Products extends Way("batched products", "products")
    case Kernel extends Way("one kernel", "kernel")

  /** For up to `rows` rows on up to `reach` positions, `way`. */
  final case class Cell(rows: Int, reach: Int, way: Way)

  /** From `reach` positions on, the kernel for batches in blocks of `tiles` tiles of rows of
    * one query head (`Attention.headBlock`), in its usual blocks where `tiles` is 0, or in
    * blocks of its usual rows and fewer query heads where it is `FewerHeads` (`Attention.fewerHeads`).
    */
  final case class HeadBlocks(reach: Int, tiles: Int)

  /** The way for every number of rows and of positions: the cell of the next measured sizes
    * up, or of the largest.
    *
    * @param blocks the shape of block the kernel for batches was measured to be fastest in,
    *               by the positions it was measured on; none where it is the usual one throughout
    * @param wide   the prompt-batch route chosen for `D = 256` heads (`WideBatch.Choice`), if
    *               faster than the 8-row wide kernel
    */
  final case class Plan(cells: Seq[Cell], blocks: Seq[HeadBlocks] = Nil, wide: Option[WideBatch.Choice] = None):
    // A call looks up a column in every attention layer. Keep the cells
    // in file order for writing and sort the lookup table just once.
    private val columns = cells.groupBy(_.reach).toVector.sortBy(_._1).map((at, column) => at -> column.sortBy(_.rows))
    private val shapes  = blocks.sortBy(_.reach)

    def way(rows: Int, reach: Int): Option[Way] =
      columns.find(_._1 >= reach).orElse(columns.lastOption).map { (_, column) =>
        column.find(_.rows >= rows).getOrElse(column.last).way
      }

    /** The tiles of rows of one query head in a block for a span that ends at `reach`
      * positions: what was measured on the most positions that are no more. 0: the usual block.
      */
    def headTiles(reach: Int): Int = shapes.takeWhile(_.reach <= reach).lastOption.fold(0)(_.tiles)

    /** As a line of text, to be kept between runs. */
    def written: String =
      (cells.map(cell => s"${cell.rows}:${cell.reach}:${cell.way.name}") ++ blocks.map(b => s"$BlocksWritten${b.reach}:${b.tiles}") ++ wide.map(_.written)).mkString(",")

    /** As one would say it: for each number of positions, the ways by rows, neighbours of
      * one way joined, and numbers of positions with the same answer joined too.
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
    /** What `written` wrote, if it is that. */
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

  /** The key of a kept plan: `attention-v7` for these heads, reach and most rows. A plan kept
    * under another key is measured again.
    */
  def key(shape: Heads, reach: Int, mostRows: Int): String =
    s"attention-v7 ${shape.heads} ${shape.kvHeads} ${shape.headDim} ${shape.window} $reach $mostRows"

  /** The tiles of rows of one query head that a block is tried with, beside the usual block. */
  val HeadTiles: Seq[Int] = Seq(12, 4)

  /** In place of a number of tiles: the usual tiles of rows of a block with fewer of its query
    * heads, four warps to a block. The rows of a block are the usual ones, so this shape has
    * the usual bits under a window too, where the blocks of one head are not taken.
    */
  val FewerHeads: Int = -4

  /** The shapes of block that are tried against the usual one. */
  val Shapes: Seq[Int] = HeadTiles :+ FewerHeads

  /** The most positions on which the shapes of block are timed. What is ahead there stays
    * ahead beyond (an RTX A4000, 40 heads on 8 of 128, 1,024 rows in blocks of 12 tiles: 1.18
    * times at 8,192 positions and 1.2 to 1.3 at 16,384), and timings on 16,384 positions
    * would be most of what the trial takes.
    */
  private[cuda] val BlockTrialReach = 8192
  private[cuda] val BlockRuns       = 2

  /** Chooses the fastest wide prompt-batch route among `candidates` when it beats the 8-row
    * wide kernel (`WideBatch.Route.Wide8`) by more than `Scatter`, else `None`.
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

  /** In which shape of block the kernel for batches is fastest for `mostRows` rows, for each
    * of the ladder's positions up to `BlockTrialReach` on which `plan` has the kernel for
    * those rows: the fastest of the blocks of one query head where it is clearly ahead of
    * the usual block, else that. Which it is depends on the card: 12 tiles on an RTX A4000
    * from 4,096 positions (1.10 times, 1.18 at 8,192), 4 tiles on an RTX 4080 at every length
    * (1.26 times, where 12 give 1.04). Under a window that cuts only the usual rows with
    * fewer heads differ from the usual block: 32 heads on 2 of 128 on an RTX 4090, four heads
    * to a block in place of eight, 1.22 times. Nothing where the usual block is the answer throughout.
    *
    * @param time seconds `mostRows` rows ending at so many positions take in blocks of so
    *             many tiles of one head (0: the usual blocks), or `None` where there are none
    */
  def headBlocks(plan: Plan, mostRows: Int, mostReach: Int)(time: (Int, Int) => Option[Double]): Seq[HeadBlocks] =
    val top     = Math.min(mostReach, BlockTrialReach)
    val reaches = (ReachLadder.takeWhile(_ < top) :+ top).filter(reach => reach >= mostRows && plan.way(mostRows, reach).contains(Way.Kernel))
    val found   = reaches.map { reach =>
      val shaped = Shapes.flatMap(tiles => time(tiles, reach).map(tiles -> _))
      // The usual rows with fewer heads are for every row, the blocks of one head only for rows no
      // window cuts (and the positions a ring of a window holds are few, whatever was read before):
      // so they are the choice wherever no other shape is clearly faster than they are.
      val ahead  = for best <- shaped.minByOption(_(1)); usual <- time(0, reach) if best(1) * (1 + Scatter) < usual yield
        shaped.collectFirst { case (FewerHeads, seconds) if seconds <= best(1) * (1 + Scatter) => FewerHeads }.getOrElse(best(0))
      HeadBlocks(reach, ahead.getOrElse(0))
    }
    if found.forall(_.tiles == 0) then Nil else found

  /** `headBlocks` with a clock. */
  def blockTrial(plan: Plan, mostRows: Int, mostReach: Int, timer: Trials.Timer)(launch: (Int, Int) => Option[() => Unit]): Plan =
    plan.copy(blocks = headBlocks(plan, mostRows, mostReach)((tiles, reach) => launch(tiles, reach).map(run => timer.seconds(run(), runs = BlockRuns))))

  type Sample = (Way, Int, Int) => Option[() => Unit]
  private val TrialRuns = 3

  /** Warm each available way on its first sample for these heads, across both ladders. */
  def trial(mostRows: Int, mostReach: Int, timer: Trials.Timer)(sample: Sample): Plan =
    val warmed = scala.collection.mutable.Set.empty[Way]
    measure((way, rows, reach) => sample(way, rows, reach).map { launch =>
      if warmed.add(way) then timer.warmAttention(launch())
      timer.seconds(launch(), runs = TrialRuns)
    }, mostRows, mostReach)

  /** The numbers of rows and of positions that are tried. */
  val RowLadder: IArray[Int]   = IArray(1, 2, 4, 8, 16, 64, 256, 1024)
  val ReachLadder: IArray[Int] = IArray(256, 1024, 4096, 16384)

  /** A way that takes this many times as long as one that gains more with the rows is not
    * tried for more rows.
    */
  private val GivenUpAt = 2.0

  /** By how much two timings of the same thing may differ. */
  private val Scatter = 0.05

  /** Times every way for the rows and positions of the ladders and keeps the fastest of each,
    * or the way of the size below where no other is clearly faster: that of fewer rows on the
    * same positions, and for the fewest rows that of as many rows on fewer positions. (One row
    * on 1,024 positions is level between two ways on an RTX 4090 with 16 heads on 8 of 128,
    * 15.5 microseconds against 15.9, where at work one is a tenth of a token ahead: without a
    * size below, one first start in eight kept the slower.)
    *
    * @param time      seconds a span of so many rows that ends at so many positions takes by
    *                  a way, or `None` where the way does not exist for so many rows or more
    * @param mostRows  the most rows a span has
    * @param mostReach the most positions there are
    */
  def measure(time: (Way, Int, Int) => Option[Double], mostRows: Int, mostReach: Int): Plan =
    val reaches = ReachLadder.takeWhile(_ < mostReach) :+ mostReach
    Plan(reaches.foldLeft(Vector.empty[Vector[Cell]]) { (columns, reach) =>
      final case class Walk(trying: Seq[Way], cells: Vector[Cell])
      columns :+ RowLadder.takeWhile(rows => rows <= mostRows && rows <= reach).foldLeft(Walk(Way.values.toSeq, Vector.empty)) { (walk, rows) =>
        walk.trying match
          // With one way left there is nothing to compare, and it has the rest of the ladder.
          case Seq(alone) if walk.cells.nonEmpty => walk.copy(cells = walk.cells :+ Cell(rows, reach, alone))
          case _ =>
            val timed = walk.trying.flatMap(way => time(way, rows, reach).map(way -> _))
            timed.minByOption(_(1)).fold(walk) { best =>
              def behind(seconds: Double, way: Way) = timed.exists((other, less) => other.ordinal > way.ordinal && seconds > less * GivenUpAt)
              // Timings scatter: the way of the size below stays unless another is clearly faster.
              val below   = walk.cells.lastOption.orElse(columns.lastOption.flatMap(_.find(_.rows == rows)))
              val staying = below.flatMap(last => timed.find(_(0) == last.way)).filter(_(1) <= best(1) * (1 + Scatter))
              // A way that does not exist for so many rows does not for more.
              Walk(timed.collect { case (way, seconds) if !behind(seconds, way) => way }, walk.cells :+ Cell(rows, reach, staying.getOrElse(best)(0)))
            }
      }.cells
    }.flatten)
