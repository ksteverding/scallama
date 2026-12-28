package scallama.cuda

import scallama.gguf.GgmlType

/** Chooses how a product with up to eight input rows is launched. The choice is how many
  * warps share a weight row in the row-wise integer kernels, or whether the product goes
  * to the tensor cores in tiles.
  *
  * A warp that takes a wide row alone loads from the row several times, one load after
  * the other. When as many warps share the row as take it in one step, no thread loads
  * twice. The card then reads more of the weights each second: on an RTX A4000, a tenth
  * more for one input row, on rows of 3,840 weights and more. A row of 1,024 4-bit
  * weights takes one warp either way. All of this depends on the card, so it is measured
  * when a model is loaded (`measure`). Until then a default stands in (`byDefault`).
  *
  * The engine measures with a short test at load, and the card runs at its full clock
  * during it. A card whose power limit throttles it under load (`PowerLimit`) lowers its
  * clock for everything, and kernel shapes differ in how much they draw. On an RTX A4000
  * at 140 W the same product ran at 1,725 MHz with one warp on a row, 1,605 MHz with
  * two, 1,335 MHz with five, and 1,035 MHz with eight. Once the card is hot, one request
  * of gemma3:4b made 75.8 to 76.9 tok/s with the wider choices of the short test, and
  * 88.7 to 89.4 tok/s with stored choices of one and two warps. The rules therefore try
  * up to two warps on a weight row for one input row or several.
  *
  * With several input rows, a warp to a row multiplies every weight once for each input
  * row. The tensor cores multiply sixteen weight rows by eight input rows in one
  * instruction (`few_*` in `tensor.cu`). So a tile costs the same for two rows as for
  * eight, and little more than reading the weights. But it reads sixteen rows at a time,
  * which a card does more slowly than a row at a time. Which of the two is faster also
  * depends on the card. On the A4000 the tiles are 1.2 to 1.8 times as fast for eight
  * rows in a short test, and faster still under load, where they draw less. From
  * `TilesFrom` input rows on, a preset sends the product to the tiles. An RTX 4090, whose
  * 450 W limit does not throttle it under load, reads a row at a time at 850 GB/s. It
  * multiplies the large matrices of a 14B model faster by rows for any number of input
  * rows up to eight (four requests together: 331 tok/s, where the tiles made 202 tok/s),
  * and it multiplies the small matrices of a 0.6B model faster in tiles. So on a card
  * that is not throttled, everything is measured: every number of warps for any number
  * of input rows, and the tiles from two rows on.
  */
private object RowSharing:
  /** The most warps on a row: a block has room for 32, and beyond 16 nothing was gained. */
  val MostWarps = 16

  /** The numbers of input rows that are measured; the others take the next one up. */
  val Measured: IArray[Int] = IArray(1, 2, 3, 4, 8)

  /** The input row counts beyond what one launch of the row-wise kernels takes. One launch
    * of tiles takes up to sixteen input rows in two tiles of input rows for each warp, and
    * up to thirty-two in four. Nine to sixteen rows go as sixteen do, and more go as
    * thirty-two.
    */
  val Beyond: IArray[Int] = IArray(16, 32)

  /** The entries of a choice: one for each of one to eight input rows, one for each of `Beyond`. */
  private val Places = Kernels.MaxRowsPerPass + Beyond.length

  /** The entry for a number of input rows, and the fewest rows an entry stands for. */
  private def place(inputs: Int): Int =
    if inputs <= Kernels.MaxRowsPerPass then Math.max(inputs, 1) - 1
    else Kernels.MaxRowsPerPass + Some(Beyond.indexWhere(_ >= inputs)).filter(_ >= 0).getOrElse(Beyond.length - 1)
  private def fewest(place: Int): Int =
    if place <= Kernels.MaxRowsPerPass then place + 1 else Beyond(place - Kernels.MaxRowsPerPass - 1) + 1

  /** The input row counts compared on serving passes, and tried by older tune records: the
    * measured counts with several rows. Heat takes tens of seconds to respond to a
    * single-row layout, which is longer than the comparison blocks last under load.
    */
  val AtWork: IArray[Int] = Measured.filter(_ > 1)

  /** A way is worth trying under load if a short test did not find it slower than the
    * fastest way by more than this. A short test cannot see the clock that a way leaves
    * the card at when the card is at its power limit. The widest difference seen in that
    * clock was 1,725 MHz to 1,035 MHz, which is a factor of 1.67.
    */
  val WorthTrying = 1.7

  /** A choice that is this close to the best is taken if it has fewer warps. */
  private val Scatter = 0.01

  /** The most warps on a weight row in the rules for a throttled card. */
  val MostWhenThrottled = 2

  /** The numbers of warps that can share a tile of sixteen weight rows. */
  val TileWarps: Seq[Int] = Seq(1, 2, 4, 8)

  /** The fewest input rows that go to tiles, where a format has tiles, on a card whose
    * power limit throttles it under load. There this is a preset, not a measurement, for
    * the same reason as the two-warp limit. In a short test a warp to a row is still
    * faster at four input rows on some matrices (the 6-bit ones of qwen3:14b that are
    * 5,120 wide), but under load it is behind. On an RTX A4000 with four requests
    * together, a warp to a row made 96 tok/s in total, the choice of a short test made
    * 106 (it sent the other matrices to tiles), and tiles for all matrices made 108. At
    * three rows the two are level, or a warp to a row is faster (85 against 83).
    */
  val TilesFrom = 4

  /** The most warps that share a stack of weight rows (`Way.Stacked`). A stack is for a
    * card that spends its time, with several input rows, loading the input once for every
    * weight row. On compute capability 6.1, one warp to four rows is faster by a third
    * with four input rows. More warps on a stack were never faster there.
    */
  val MostForStacked = 2

  /** A way to launch a product of a few rows. */
  enum Way:
    /** Every weight row by itself, shared by `warps` warps. */
    case Rows(warps: Int)

    /** A single-row Q4_K or Q6_K product with one whole quantization group per thread. */
    case Groups(warps: Int)

    /** Sixteen weight rows to a tile on the tensor cores, shared by `warps` warps. */
    case Tiles(warps: Int)

    /** `rows` weight rows at once, shared by `warps` warps. The input is loaded once for
      * all of them. Used for two through `Kernels.MaxRowsPerPass` input rows.
      */
    case Stacked(warps: Int, rows: Int)

    /** Eight input rows at a time, and each group of eight uses the plan for eight rows.
      * Used for more rows than one launch of the row-wise kernels takes, where one launch
      * of tiles is not faster.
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

    /** Returns a choice that uses `way` for `inputs` input rows (one of the measured
      * numbers) and for the smaller row counts that go as it does.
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

  /** The number of threads that take a row of `cols` weights in one step. A thread takes
    * 32 weights of these formats, and sixteen weights of the other formats.
    */
  def threads(tpe: GgmlType, cols: Int): Int = tpe match
    case GgmlType.Q4_K | GgmlType.Q5_K | GgmlType.MXFP4 | GgmlType.Q4_0 | GgmlType.Q2_0 => cols / 32
    case added if KernelRows.AddedFormats(added) => cols / 32
    case _ => cols / 16

  /** The warps that take a row in one step, as far as a block has room. */
  def onePass(tpe: GgmlType, cols: Int): Int = Math.clamp((threads(tpe, cols) + Kernels.Warp - 1) / Kernels.Warp, 1, MostWarps)

  /** The default where nothing was measured: one input row uses up to eight warps to take
    * a row in one step, more input rows use two warps, and products of more than eight
    * rows go eight at a time.
    */
  def byDefault(tpe: GgmlType, cols: Int): Chosen =
    val most = onePass(tpe, cols)
    Chosen(IArray.tabulate(Kernels.MaxRowsPerPass)(i => Way.Rows(if i == 0 then Math.min(most, 8) else Math.min(most, MostWhenThrottled))) ++ Chosen.inEights)

  /** The warp counts to try for tiles: up to one warp for each 256 weights of a row. On a
    * wide row this leaves at least one whole K block, or eight Q4_0 blocks, for each warp.
    */
  def tileCandidates(cols: Int): Seq[Int] = TileWarps.filter(_ <= Math.max(1, cols / 256))

  /** The numbers of warps worth trying on a row: up to what takes it in one step. */
  def candidates(tpe: GgmlType, cols: Int): Seq[Int] =
    val most = onePass(tpe, cols)
    (Seq(1, 2, 4, 8, MostWarps) :+ most).filter(_ <= most).distinct.sorted

  /** The physical choices for one format and matrix width. Each single-row entry point can
    * have its own register limit. Each warp count is tried once for each layout, in order
    * of increasing warp count. When times are tied, the ordinary row layout comes first.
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

    /** Older rules records timed every single-row choice. They keep their other rows when
      * the winner is outside the narrower set and only a replacement for the winner is
      * needed.
      */
    def needsSingleton(saved: Chosen): Boolean = !stableSingleton && !rulesSingleton.contains(saved.way(1))

    def rulesFrom(saved: Chosen, measured: => Way): Chosen =
      if needsSingleton(saved) then saved.withWay(1, measured) else saved

    /** The stacks of weight rows for several input rows, each with up to `MostForStacked` warps. */
    val stacked: Seq[Way] = for k <- stacks; w <- rows.filter(_ <= MostForStacked) yield Way.Stacked(w, k)

    def hasChoice: Boolean = singleton.size > 1 || rows.size + tiles.size + stacked.size > 1

    /** The names accepted by the existing tuning interface. That interface keeps its row
      * and tile overrides, including a bare warp count for the ordinary single-row product.
      */
    def ways(inputs: Int): Seq[Way] =
      val ordinary = rows.map(Way.Rows(_)) ++ tiles.map(Way.Tiles(_))
      if inputs == 1 && rowOnlySingleton then singleton
      else if inputs == 1 then (ordinary ++ singleton).distinct else ordinary ++ stacked

    /** Tune can try each single-row choice that the load trial could launch. */
    def tuneWays(inputs: Int): Seq[Way] = if inputs == 1 then singleton else ways(inputs)

    /** Reads a stored plan, or returns none where this card or matrix cannot run it. For a
      * single row, a number means the ordinary row layout. A group needs a kernel for this
      * width, and tiles are refused where a single row must stay in rows
      * (`rowOnlySingleton`). A stack needs its compiled kernels.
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

  /** Times the candidates for each measured number of input rows and keeps the fastest way
    * for each. If another way is as fast with fewer warps, it keeps that one. On a card
    * whose power limit throttles it under load (`throttled`), the presets above choose the
    * candidates. Below `TilesFrom` input rows, it tries `rows` warps to a row, up to
    * `MostWhenThrottled`, except for stable single-row arithmetic. From `TilesFrom` rows
    * on, it tries `tiles` warps to a tile, where there are tiles. Where
    * `compareWhenThrottled` is set (Q4_0, and Q8_0 on some cards, with 16-bit inputs), it
    * tries both at four and eight rows. On any other card, it tries every single-row way
    * for one input row, and all of `rows`, `stacked` and `tiles` for several rows.
    *
    * More than eight rows go in one launch of tiles, or eight rows at a time. On a throttled
    * card they go as eight rows do: in the same tiles as eight rows, where eight rows use
    * tiles. On any other card, one launch of tiles is timed for each count in `Beyond`, unless
    * a grid takes the whole batch in one launch anyway (`batchGrid`).
    * That launch is taken when it is faster than the eight-row launches it would replace.
    * (An RTX 4090 multiplies eight rows faster by rows on some matrices, and sixteen rows
    * faster in tiles on all of them.)
    *
    * @param time the seconds a product takes in that way, for so many input rows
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
      // A batch grid covers all inputs in one launch. Its tile shape depends on the total
      // height, not on the sample that this trial uses.
      if tiles.isEmpty || candidates.batchGrid then Way.InEights
      else if throttled then (eight match { case tiled: Way.Tiles => tiled; case _ => Way.InEights })
      else
        val (way, seconds) = fastest(tiles, inputs, time)
        if seconds < eightSeconds * inputs / Kernels.MaxRowsPerPass then way else Way.InEights
    }
    Chosen(IArray.tabulate(Kernels.MaxRowsPerPass)(i => few(Measured.indexWhere(_ >= i + 1))(0)) ++ more)

  /** Runs `measure` for each value of `throttled`, using one measurement. Every way is
    * timed once, when the first case asks for it. A throttled card tries only part of what
    * any other card tries, so both cost what the card that tries everything costs.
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

  /** The fewest input rows from which tiles are taken, where the two ways were timed
    * against each other for the measured numbers and nothing else was to choose. It is one
    * above the last number where a warp to a row was faster; the numbers in between go as
    * the next one up. If rows were still faster at the largest measured number, the result
    * is above all measured numbers.
    *
    * @param faster whether tiles are faster for so many input rows
    */
  def tilesFrom(faster: Int => Boolean): Int = Measured.filter(_ > 1).findLast(inputs => !faster(inputs)).fold(2)(_ + 1)

  /** The key under which the way for weights of a format and width is kept between runs,
    * where the largest matrices of that kind have `rows` rows. The choice is measured on
    * those matrices and tried under load on all of them. So two models whose matrices of a
    * format and width differ in rows do not share the key. (The projections after attention
    * are 2,048 wide in gemma3:4b and in qwen3:0.6b, with 2,560 rows in one and 1,024 rows
    * in the other, and the two measured different ways for them.)
    */
  def kept(tpe: GgmlType, cols: Int, rows: Int): String = s"row warps $tpe $cols, $rows rows"

  /** How many rows a block of the grid holds with so many warps on a row. */
  def rowsOfBlock(warps: Int): Int = Math.max(1, Kernels.RowsPerBlock / warps)
