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

  /** The way for every number of rows and of positions: the cell of the next measured sizes
    * up, or of the largest.
    */
  final case class Plan(cells: Seq[Cell]):
    // A call looks up a column in every attention layer. Keep the cells
    // in file order for writing and sort the lookup table just once.
    private val columns = cells.groupBy(_.reach).toVector.sortBy(_._1).map((at, column) => at -> column.sortBy(_.rows))

    def way(rows: Int, reach: Int): Option[Way] =
      columns.find(_._1 >= reach).orElse(columns.lastOption).map { (_, column) =>
        column.find(_.rows >= rows).getOrElse(column.last).way
      }

    /** As a line of text, to be kept between runs. */
    def written: String = cells.map(cell => s"${cell.rows}:${cell.reach}:${cell.way.name}").mkString(",")

    /** As one would say it: for each number of positions, the ways by rows, neighbours of
      * one way joined, and numbers of positions with the same answer joined too.
      */
    def described: String =
      val byReach = columns.map { (at, column) =>
        val joined = column.foldRight(List.empty[Cell])((cell, rest) => if rest.headOption.exists(_.way == cell.way) then rest else cell :: rest)
        at -> joined.init.map(c => s"${c.way.described} up to ${c.rows} row${if c.rows == 1 then "" else "s"}").appended(s"${joined.last.way.described}${if joined.sizeIs > 1 then " beyond" else ""}").mkString(", ")
      }
      val joined = byReach.foldRight(List.empty[(Int, String)])((entry, rest) => if rest.headOption.exists(_(1) == entry(1)) then rest else entry :: rest)
      if joined.sizeIs == 1 then joined.head(1)
      else joined.init.map((at, text) => s"on up to $at positions $text").appended(s"beyond ${joined.last(1)}").mkString("; ")

  object Plan:
    /** What `written` wrote, if it is that. */
    def read(text: String): Option[Plan] =
      val cells = text.split(',').toSeq.map(_.split(':') match
        case Array(rows, reach, way) => for r <- rows.toIntOption; p <- reach.toIntOption; w <- Way.values.find(_.name == way) yield Cell(r, p, w)
        case _                       => None)
      Option.when(cells.nonEmpty && cells.forall(_.isDefined))(Plan(cells.flatten))

  /** A plan that an earlier trial kept must be measured again: one timed before the attention
    * warm-up (kept as `attention`), and one in which one row took the bare minimum of level
    * timings (`attention-v2`).
    */
  def key(shape: Heads, reach: Int, mostRows: Int): String =
    s"attention-v4 ${shape.heads} ${shape.kvHeads} ${shape.headDim} ${shape.window} $reach $mostRows"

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
