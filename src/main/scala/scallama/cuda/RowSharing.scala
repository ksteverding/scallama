package scallama.cuda

import scallama.gguf.GgmlType

/** How a product with up to eight input rows is launched: how many warps share a weight
  * row in the row-wise integer kernels, or whether it goes to the tensor cores in tiles.
  *
  * A warp that walks a wide row alone loads from it several times, one load after the other.
  * With as many warps on the row as take it in one step no thread loads twice, and the card
  * then reads more of the weights a second: on an RTX A4000 a tenth more for one input row,
  * on rows of 3,840 weights and more. A row of 1,024 4-bit weights is one warp's either way.
  * All of this is the card's doing, so it is measured when a model is loaded (`measure`);
  * until then a default stands in (`byDefault`).
  *
  * What is measured is a short burst, in which the card runs at its full clock. A card
  * that its power limit throttles at work (`PowerLimit`) lowers the clock for everything, and
  * the shapes differ in what they draw: on an RTX A4000 at 140 W the same product ran at
  * 1,725 MHz with one warp on a row, 1,605 with two, 1,335 with five and 1,035 with eight.
  * Once the card is hot, one request of gemma3:4b made 75.8 to 76.9 tok/s with the
  * burst's wider choices and 88.7 to 89.4 with stored choices of one and two warps.
  * The rules therefore try up to two warps on a weight row for one or several input rows.
  *
  * With several input rows a warp to a row multiplies every weight once for each of them.
  * The tensor cores multiply sixteen weight rows by eight input rows in one instruction
  * (`few_*` in `tensor.cu`), so such a tile costs the same for two rows as for eight and
  * little more than reading the weights; but it reads sixteen rows at a time, which a
  * card does more slowly than a row at a time. Which of the two is faster is the card's
  * doing again. On the A4000 the tiles are 1.2 to 1.8 times as fast for eight rows in a
  * burst and more at work, where they draw less, and from `TilesFrom` input rows on a
  * product goes there by a preset. An RTX 4090, which its limit of 450 W does not throttle at work,
  * reads a row at a time at 850 GB/s and multiplies the large matrices of a 14B model
  * faster by rows for any number of input rows up to eight (four requests together: 331
  * tok/s where the tiles made 202), and the small ones of a 0.6B model faster in tiles.
  * So on a card that is not throttled everything is measured: every number of warps for any
  * number of input rows, and the tiles from two rows on.
  */
private object RowSharing:
  /** The most warps on a row: a block has room for 32, and beyond 16 nothing was gained. */
  val MostWarps = 16

  /** The numbers of input rows that are measured; the others take the next one up. */
  val Measured: IArray[Int] = IArray(1, 2, 3, 4, 8)

  /** And beyond what a launch of the row-wise kernels takes: a launch of tiles takes up to
    * sixteen input rows as two tiles of them to a warp and up to thirty-two as four. Nine
    * to sixteen rows go as sixteen do, more as thirty-two.
    */
  val Beyond: IArray[Int] = IArray(16, 32)

  /** The places of a choice: one for each of one to eight input rows, one for each of `Beyond`. */
  private val Places = Kernels.MaxRowsPerPass + Beyond.length

  /** The place of so many input rows, and the fewest rows a place stands for. */
  private def place(inputs: Int): Int =
    if inputs <= Kernels.MaxRowsPerPass then Math.max(inputs, 1) - 1
    else Kernels.MaxRowsPerPass + Some(Beyond.indexWhere(_ >= inputs)).filter(_ >= 0).getOrElse(Beyond.length - 1)
  private def fewest(place: Int): Int =
    if place <= Kernels.MaxRowsPerPass then place + 1 else Beyond(place - Kernels.MaxRowsPerPass - 1) + 1

  /** The numbers of input rows compared on serving passes, and tried by older tune records:
    * the measured ones with several rows. Heat takes tens of seconds to respond to a
    * singleton layout, longer than the blocks compared at work.
    */
  val AtWork: IArray[Int] = Measured.filter(_ > 1)

  /** A way is worth trying at work if a burst did not find it slower than the fastest by
    * more than this. What a burst cannot see is the clock a way leaves the card at its
    * power limit, and the widest difference seen in that was 1,725 MHz to 1,035, which
    * is 1.67.
    */
  val WorthTrying = 1.7

  /** A choice that is this close to the best is taken if it has fewer warps. */
  private val Scatter = 0.01

  /** The most warps on a weight row in the rules for a throttled card.
    */
  val MostWhenThrottled = 2

  /** The numbers of warps that can share a tile of sixteen weight rows. */
  val TileWarps: Seq[Int] = Seq(1, 2, 4, 8)

  /** The fewest input rows that go to tiles, where a format has them, on a card that its
    * power limit throttles at work. There it is a preset and not a measurement, for the same
    * reason as the two warps: in a burst a warp to a row is still ahead at four input rows
    * on some matrices (the 6-bit ones of qwen3:14b that are 5,120 wide), and at work it is
    * behind (an RTX A4000, four requests together: 96 tok/s in total with a warp to a row,
    * 106 with the choice of a burst, which sent the other matrices to tiles, 108 with
    * tiles for all). At three rows the two are level or a warp to a row is ahead (85
    * against 83).
    */
  val TilesFrom = 4

  /** The most warps that share a stack of weight rows (`Way.Stacked`). A stack is there for
    * a card whose time with several input rows goes to loading the input once for every
    * weight row (compute capability 6.1: one warp to four rows is ahead by a third with four
    * input rows); more warps on it were never ahead there.
    */
  val MostForStacked = 2

  /** A way to launch a product of a few rows. */
  enum Way:
    /** Every weight row by itself, shared by `warps` warps. */
    case Rows(warps: Int)

    /** A singleton Q4_K or Q6_K product with one whole quantization group per lane. */
    case Groups(warps: Int)

    /** Sixteen weight rows to a tile on the tensor cores, shared by `warps` warps. */
    case Tiles(warps: Int)

    /** `rows` weight rows at once, shared by `warps` warps: the input is loaded once for
      * all of them. For two through `Kernels.MaxRowsPerPass` input rows.
      */
    case Stacked(warps: Int, rows: Int)

    /** Eight input rows at a time, each eight as eight go: for more rows than a launch of
      * the row-wise kernels takes, where one launch of tiles is not the faster.
      */
    case InEights

    /** As one would say it. */
    def said: String = this match
      case Rows(1)      => "1 warp to a row"
      case Rows(warps)  => s"$warps warps to a row"
      case Groups(warps) => s"${Rows(warps).said}, one group per lane"
      case Tiles(1)     => "tiles of 1 warp"
      case Tiles(warps) => s"tiles of $warps warps"
      case Stacked(1, rows)     => s"1 warp to $rows rows"
      case Stacked(warps, rows) => s"$warps warps to $rows rows"
      case InEights     => "eight at a time"

    /** A bare warp count keeps the ordinary row layout. Prefixes distinguish tiles and whole groups. */
    def written: String = this match
      case Rows(warps)  => warps.toString
      case Groups(warps) => s"g$warps"
      case Tiles(warps) => s"t$warps"
      case Stacked(warps, rows) => s"s${rows}x$warps"
      case InEights     => "eights"

  object Way:
    def read(written: String): Option[Way] =
      if written == "eights" then Some(InEights)
      else if written.startsWith("t") then written.drop(1).toIntOption.filter(TileWarps.contains).map(Tiles(_))
      else if written.startsWith("s") then
        written.drop(1).split('x') match
          case Array(rows, warps) =>
            for k <- rows.toIntOption.filter(Kernels.StackedRows.contains); w <- warps.toIntOption.filter(w => w >= 1 && w <= MostWarps) yield Stacked(w, k)
          case _ => None
      else
        val groups = written.startsWith("g")
        written.stripPrefix("g").toIntOption.filter(warps => warps >= 1 && warps <= MostWarps).map(n => if groups then Groups(n) else Rows(n))

  /** The way for 1 to `Kernels.MaxRowsPerPass` input rows, and for each of `Beyond`. */
  final case class Chosen(byInputs: IArray[Way]):
    def way(inputs: Int): Way = byInputs(place(inputs))

    /** With `way` for `inputs` input rows, one of the measured numbers, and for the
      * numbers below it that go as it does.
      */
    def withWay(inputs: Int, way: Way): Chosen =
      Chosen(IArray.tabulate(byInputs.length)(i => if i < Kernels.MaxRowsPerPass && Measured.find(_ >= i + 1).contains(inputs) then way else byInputs(i)))

    /** The most input rows that go in one launch: eight, or as many as tiles were chosen for. */
    def most: Int = Beyond.zip(byInputs.drop(Kernels.MaxRowsPerPass)).takeWhile((_, way) => way != Way.InEights).lastOption.fold(Kernels.MaxRowsPerPass)(_(0))

    /** As one line, to be kept between runs. */
    def written: String = byInputs.map(_.written).mkString(" ")

    /** As one would say it: "5 warps to a row (2 from 2 input rows, tiles of 4 warps from 5 input rows)". */
    def described: String =
      val runs = byInputs.indices.foldRight(List.empty[(Int, Way)])((i, rest) => if rest.headOption.exists(_(1) == byInputs(i)) then (fewest(i), byInputs(i)) :: rest.tail else (fewest(i), byInputs(i)) :: rest)
      def warps(n: Int) = if n == 1 then "1 warp" else s"$n warps"
      def said(way: Way, alone: Boolean) = way match
        case Way.Rows(n)  => if alone then s"${warps(n)} to a row" else n.toString
        case way: Way.Groups => way.said
        case Way.Tiles(n) => s"tiles of ${warps(n)}"
        case way: Way.Stacked => way.said
        case Way.InEights => "eight at a time"
      runs match
        case (_, only) :: Nil   => said(only, alone = true)
        case (_, first) :: more => s"${said(first, alone = true)} (${more.map((from, way) => s"${said(way, alone = false)} from $from input rows").mkString(", ")})"
        case Nil                => ""

  object Chosen:
    def read(written: String): Option[Chosen] =
      val words = written.split(' ')
      val ways  = words.flatMap(Way.read)
      val misplaced = ways.indices.exists { i =>
        ways(i) match
          case Way.Groups(_)     => i != 0
          case Way.Stacked(_, _) => i == 0 || i >= Kernels.MaxRowsPerPass
          case _                 => false
      }
      Option.when(words.length == Places && ways.length == Places && !misplaced)(Chosen(IArray.unsafeFromArray(ways)))

    /** The same number of warps on a row whatever the input rows, eight of them at a time. */
    def all(warps: Int): Chosen = Chosen(IArray.fill(Kernels.MaxRowsPerPass)(Way.Rows(Math.clamp(warps, 1, MostWarps))) ++ inEights)

    /** For every number of rows beyond eight, eight at a time. */
    private[RowSharing] def inEights: IArray[Way] = IArray.fill(Beyond.length)(Way.InEights)

  /** The threads that take a row of `cols` weights in one step: a thread takes
    * 32 weights of these formats, and sixteen of the others.
    */
  def threads(tpe: GgmlType, cols: Int): Int = tpe match
    case GgmlType.Q4_K | GgmlType.Q5_K | GgmlType.MXFP4 | GgmlType.Q4_0 | GgmlType.Q2_0 => cols / 32
    case added if KernelRows.AddedFormats(added) => cols / 32
    case _ => cols / 16

  /** The warps that take a row in one step, as far as a block has room. */
  def onePass(tpe: GgmlType, cols: Int): Int = Math.clamp((threads(tpe, cols) + Kernels.Warp - 1) / Kernels.Warp, 1, MostWarps)

  /** Where nothing was measured: a row in one step by up to eight warps for one input row,
    * by two for more, eight input rows at a time.
    */
  def byDefault(tpe: GgmlType, cols: Int): Chosen =
    val most = onePass(tpe, cols)
    Chosen(IArray.tabulate(Kernels.MaxRowsPerPass)(i => Way.Rows(if i == 0 then Math.min(most, 8) else Math.min(most, MostWhenThrottled))) ++ Chosen.inEights)

  /** Try up to one warp per 256 weights on a row. This leaves at least one
    * whole K block, or eight Q4_0 blocks, per warp on a wide row.
    */
  def tileCandidates(cols: Int): Seq[Int] = TileWarps.filter(_ <= Math.max(1, cols / 256))

  /** The numbers of warps worth trying on a row: up to what takes it in one step. */
  def candidates(tpe: GgmlType, cols: Int): Seq[Int] =
    val most = onePass(tpe, cols)
    (Seq(1, 2, 4, 8, MostWarps) :+ most).filter(_ <= most).distinct.sorted

  /** Physical choices for one format and matrix width. Each singleton entry point can
    * have its own register limit. Try a width once per layout, in order of increasing
    * warp count, keeping the ordinary row layout first when the times are tied.
    */
  final case class Candidates(rows: Seq[Int], tiles: Seq[Int], rowLimit: Int = MostWarps, groupLimit: Int = 0, rowOnlySingleton: Boolean = false,
                              stacks: Seq[Int] = Seq.empty, stableSingleton: Boolean = false, compareWhenThrottled: Boolean = false, batchGrid: Boolean = false):
    val singleton: Seq[Way] =
      val widths = (rows ++ Seq(rowLimit, groupLimit).filter(n => n > 0 && n < rows.last)).distinct.sorted
      widths.flatMap(n => Option.when(n <= rowLimit)(Way.Rows(n)).toList ++ Option.when(n <= groupLimit)(Way.Groups(n)))

    val rulesSingleton: Seq[Way] = if stableSingleton then singleton else singleton.collect {
      case w @ Way.Rows(n) if n <= MostWhenThrottled => w
      case w @ Way.Groups(n) if n <= MostWhenThrottled => w
    }

    /** Older rules records timed every singleton. Keep their other rows when the
      * winner is outside the narrower field and only its replacement is needed.
      */
    def needsSingleton(saved: Chosen): Boolean = !stableSingleton && !rulesSingleton.contains(saved.way(1))

    def rulesFrom(saved: Chosen, measured: => Way): Chosen =
      if needsSingleton(saved) then saved.withWay(1, measured) else saved

    /** The stacks of weight rows for several input rows, each with up to `MostForStacked` warps. */
    val stacked: Seq[Way] = for k <- stacks; w <- rows.filter(_ <= MostForStacked) yield Way.Stacked(w, k)

    def hasChoice: Boolean = singleton.size > 1 || rows.size + tiles.size + stacked.size > 1

    /** The names accepted by the existing tuning interface. Keep its row and tile
      * overrides, including a bare warp count for the ordinary singleton.
      */
    def ways(inputs: Int): Seq[Way] =
      val ordinary = rows.map(Way.Rows(_)) ++ tiles.map(Way.Tiles(_))
      if inputs == 1 && rowOnlySingleton then singleton
      else if inputs == 1 then (ordinary ++ singleton).distinct else ordinary ++ stacked

    /** Tune can try each physical singleton that the load trial could launch. */
    def tuneWays(inputs: Int): Seq[Way] = if inputs == 1 then singleton else ways(inputs)

    /** A numeric singleton in an existing plan uses the ordinary row layout. A group
      * entry requires that the kernel can actually launch it for this width, and a stack
      * that its kernels were compiled.
      */
    def read(written: String): Option[Chosen] = Chosen.read(written).filter { chosen =>
      val singletonFits = chosen.way(1) match
        case groups: Way.Groups => singleton.contains(groups)
        case _: Way.Tiles | Way.InEights if rowOnlySingleton => false
        case _                  => true
      singletonFits && (2 to Kernels.MaxRowsPerPass).forall(n => chosen.way(n) match { case Way.Stacked(_, k) => stacks.contains(k); case _ => true })
    }

  private def fastest(tried: Seq[Way], inputs: Int, time: (Way, Int) => Double): (Way, Double) =
    val timed = tried.map(way => way -> time(way, inputs))
    val least = timed.map(_(1)).min
    timed.find(_(1) <= least * (1 + Scatter)).getOrElse(timed.head)

  /** Times the candidates for the measured numbers of input rows and keeps the fastest of
    * each, or one with fewer warps that is as fast. On a card that its power limit throttles
    * at work (`throttled`), by the presets above: up to `TilesFrom` input rows among `rows` warps
    * to a row (up to `MostWhenThrottled`, except for stable singleton arithmetic), from there on among `tiles`
    * warps to a tile, where there are tiles. For Q4_0 with 16-bit inputs try
    * both at four and eight rows. On any other card, among all of `rows` and, for
    * several input rows, all of `tiles`.
    *
    * More rows than eight go in one launch of tiles or eight at a time. On a card that is
    * throttled they go as eight do: in the tiles of eight, where those are tiles. On any other a
    * launch of tiles is timed for each of `Beyond` and taken where it is faster than as
    * many launches of eight rows as that would be. (An RTX 4090 multiplies eight rows
    * faster by rows on some matrices and sixteen faster in tiles on all of them.)
    *
    * @param time seconds a product takes in that way, for so many input rows
    */
  def measure(candidates: Candidates, throttled: Boolean, time: (Way, Int) => Double): Chosen =
    val rows = candidates.rows.map(Way.Rows(_))
    val limited = candidates.rows.filter(_ <= MostWhenThrottled).map(Way.Rows(_))
    val tiles = candidates.tiles.map(Way.Tiles(_))
    val few = Measured.map { inputs =>
      fastest(
        if inputs == 1 then (if throttled then candidates.rulesSingleton else candidates.singleton)
        else if !throttled then rows ++ candidates.stacked ++ tiles
        else if inputs >= TilesFrom && candidates.compareWhenThrottled then limited ++ tiles
        else if inputs >= TilesFrom && tiles.nonEmpty then tiles
        else limited,
        inputs, time,
      )
    }
    val (eight, eightSeconds) = few.last
    val more = Beyond.map { inputs =>
      // A batch grid covers all inputs in one launch. Its tile shape
      // depends on the total height, not the sample used in this trial.
      if tiles.isEmpty || candidates.batchGrid then Way.InEights
      else if throttled then (eight match { case tiled: Way.Tiles => tiled; case _ => Way.InEights })
      else
        val (way, seconds) = fastest(tiles, inputs, time)
        if seconds < eightSeconds * inputs / Kernels.MaxRowsPerPass then way else Way.InEights
    }
    Chosen(IArray.tabulate(Kernels.MaxRowsPerPass)(i => few(Measured.indexWhere(_ >= i + 1))(0)) ++ more)

  /** `measure` for each of `throttled`, from one measurement: every way is timed once, for
    * the first that asks for it. What a card that is throttled tries is a part of what any
    * other tries, so that both cost what the one with everything tried costs.
    */
  def measureEach(candidates: Candidates, throttled: Seq[Boolean], time: (Way, Int) => Double,
                  saved: Map[Boolean, Chosen] = Map.empty, report: Boolean = false): Map[Boolean, Chosen] =
    // The times so far, by way and input rows: this measurement's, which nothing else sees.
    val timed = scala.collection.mutable.HashMap.empty[(Way, Int), Double]
    val once  = (way: Way, inputs: Int) => timed.getOrElseUpdate((way, inputs), time(way, inputs))
    throttled.distinct.sorted.map { rules =>
      lazy val measured = measure(candidates, rules, once)
      if report then measured: Unit
      val chosen = saved.get(rules) match
        case Some(old) if rules => candidates.rulesFrom(old, fastest(candidates.rulesSingleton, 1, once)(0))
        case Some(old)          => old
        case None               => measured
      rules -> chosen
    }.toMap

  /** From how many input rows on tiles are taken where the two ways were timed against
    * each other for the measured numbers and nothing else was to choose: from above the
    * last number for which a warp to a row was the faster (the numbers in between go as
    * the next one up), so never if that is the most.
    *
    * @param faster whether tiles are faster for so many input rows
    */
  def tilesFrom(faster: Int => Boolean): Int = Measured.filter(_ > 1).findLast(inputs => !faster(inputs)).fold(2)(_ + 1)

  /** Under what the way for weights of a format and width is kept between runs, where the
    * largest matrices of that kind have `rows` rows: the choice is measured on those, and
    * tried at work on all of them, so two models whose matrices of a format and width
    * differ in rows do not share it (the projections after attention are 2,048 wide in
    * gemma3:4b and in qwen3:0.6b, with 2,560 rows in one and 1,024 in the other, and the
    * two measured different ways for them).
    */
  def kept(tpe: GgmlType, cols: Int, rows: Int): String = s"row warps $tpe $cols, $rows rows"

  /** How many rows a block of the grid holds with so many warps on a row. */
  def rowsOfBlock(warps: Int): Int = Math.max(1, Kernels.RowsPerBlock / warps)
