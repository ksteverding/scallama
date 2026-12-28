package scallama.cuda

/** Which way of multiplying a weight matrix with a batch is the fastest for how many rows.
  *
  * Row-wise kernels do well on a few rows. Larger batches can use tensor cores with
  * packed weights and integer or float16 inputs. cuBLAS needs float16 copies of the
  * weights, which may already be at hand.
  * Where one takes over from the other depends on the device and on the matrix, so it is
  * measured when a model has been loaded, not written down.
  */
private object Calibration:

  /** The ways to multiply, in the order in which they gain as batches grow: each scales better
    * with the number of rows than the one before it.
    */
  enum Route(val described: String, val name: String):
    case RowWise extends Route("row-wise kernels", "rows")
    case Tiled extends Route("tensor cores", "tiles")
    case Laid extends Route("tensor cores in larger tiles", "larger-tiles")
    case HalfTiles extends Route("packed Q4_K with float16 inputs", "half-tiles")
    case Float16 extends Route("float16", "float16")

    def usesHalfInput: Boolean = this == HalfTiles || this == Float16

  /** For batches of up to `rows` rows, `route`. */
  final case class Choice(rows: Int, route: Route)

  /** The route for every batch size: choices by ascending size, the last one also for
    * everything larger.
    */
  final case class Plan(choices: Seq[Choice]):
    def route(rows: Int): Route = choices.find(_.rows >= rows).orElse(choices.lastOption).fold(Route.Float16)(_.route)

    /** The same with neighbours of one route joined, as one would say it. */
    def described: String =
      val joined = choices.foldRight(List.empty[Choice])((choice, rest) => if rest.headOption.exists(_.route == choice.route) then rest else choice :: rest)
      joined.init.map(c => s"${c.route.described} up to ${c.rows} rows").appended(s"${joined.last.route.described} beyond").mkString(", ")

  object Plan:
    /** Without a measurement: the tensor cores up to `tiledRows` rows if that is more than
      * nothing (in larger tiles where a matrix has them), and float16 from there.
      */
    def unmeasured(tiledRows: Int): Plan =
      Plan(Option.when(tiledRows > 0)(Choice(tiledRows, Route.Laid)).toSeq :+ Choice(Int.MaxValue, Route.Float16))

  final case class Sample(route: Route, rows: Int, seconds: Double)

  /** What was measured for one matrix: every route at the sizes where it was tried, float16
    * on weights that are float16 already, and what decoding the weights takes. A batch that
    * finds the decoded form of its weights kept has a plan of its own: without the
    * decoding, float16 is the fastest way much earlier.
    *
    * @param sizes the sizes that were gone through, each with the route that had it to
    *              itself where nothing was timed any more
    */
  final case class Measured(samples: Seq[Sample], sizes: Seq[(Int, Option[Route])], decoding: Double):
    private def seconds(sample: Sample, share: Double, foreseen: Boolean): Double =
      if sample.route == Route.Float16 then sample.seconds + share * decoding + (if foreseen && sample.rows <= Kernels.MaxTileRows then Aside else 0.0)
      else sample.seconds

    /** The fastest route for every size.
      *
      * @param share how much of the decoding a batch has to bear: all of it (1) if the
      *              weights are decoded for this batch alone, none (0) if their float16
      *              form is at hand, one part in so many if so many batches follow each
      *              other through the weights and the form is kept from the first on
      * @param foreseen whether a small cuBLAS call would interrupt a captured decoder pass
      */
    def plan(share: Double, foreseen: Boolean = true): Plan =
      Plan(sizes.foldLeft(Vector.empty[Choice]) { case (choices, (rows, alone)) =>
        val timed = samples.filter(_.rows == rows)
        timed.minByOption(seconds(_, share, foreseen)).fold(choices ++ alone.map(Choice(rows, _))) { best =>
          // Timings scatter: the route of the size below stays unless another is clearly faster.
          val staying = choices.lastOption.flatMap(last => timed.find(_.route == last.route)).filter(seconds(_, share, foreseen) <= seconds(best, share, foreseen) * (1 + Scatter))
          choices :+ Choice(rows, staying.getOrElse(best).route)
        }
      })

    /** As a line of text, to be kept between runs. */
    def written: String =
      val sized = sizes.map((rows, alone) => s"$rows:${alone.fold("-")(_.name)}").mkString(",")
      s"$decoding;$sized;${samples.map(s => s"${s.route.name}:${s.rows}:${s.seconds}").mkString(",")}"

    /** How much less the batches of all sizes take together when the decoded form is at
      * hand: what keeping it for good is worth, to be set against the memory it takes.
      */
    def gain: Double = gain(foreseen = true)

    def gain(foreseen: Boolean): Double =
      sizes.map { (rows, alone) =>
        val timed = samples.filter(_.rows == rows)
        timed.map(seconds(_, 1, foreseen)).minOption.zip(timed.map(seconds(_, 0, foreseen)).minOption).fold(if alone.contains(Route.Float16) then decoding else 0.0)(_ - _)
      }.sum

  object Measured:
    /** What `written` wrote, if it is that. */
    def read(text: String): Option[Measured] =
      def route(name: String) = Route.values.find(_.name == name)
      text.split(";", -1) match
        case Array(decoding, sized, sampled) =>
          val sizes = sized.split(',').toSeq.map(_.split(':') match
            case Array(rows, alone) => rows.toIntOption.map(_ -> route(alone))
            case _                  => None)
          val samples = sampled.split(',').toSeq.filter(_.nonEmpty).map(_.split(':') match
            case Array(name, rows, seconds) => for r <- route(name); n <- rows.toIntOption; s <- seconds.toDoubleOption yield Sample(r, n, s)
            case _                          => None)
          for
            d <- decoding.toDoubleOption if sizes.nonEmpty && sizes.forall(_.isDefined) && samples.forall(_.isDefined)
            timed = samples.flatten
            rungs = sizes.flatten
            if rungs.forall((rows, alone) => alone.isDefined || timed.exists(_.rows == rows))
          yield Measured(timed, rungs, d)
        case _ => None

  /** The batch sizes that are tried. A size in between gets the answer of the next one up. */
  val Ladder: IArray[Int] = IArray(12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)

  /** A route that takes this many times as long as one that scales better is not tried at
    * larger sizes: it will not catch up. (The other way round it may.)
    */
  private[cuda] val GivenUpAt = 2.0

  /** By how much two timings of the same thing may differ. */
  private[cuda] val Scatter = 0.05

  /** What a call of the library costs a pass of a few rows beyond the time it was measured
    * to take, in seconds: a pass that is launches alone is given to the device ahead
    * (`Foresight`), and one call among them has the host walk the whole pass while the
    * device waits. On a large matrix that is nothing; on the matrices of a small model,
    * which every route multiplies in 10 to 40 µs, it is what sixteen requests together
    * waited for.
    */
  private val Aside = 30e-6

  /** Times every route at every size of the ladder.
    *
    * @param time     seconds a batch of so many rows takes by a route, float16 without the
    *                 decoding of the weights; `None` where the route does not exist
    * @param decoding seconds the decoding of the weights takes
    * @param most     the largest size to try; larger batches get its answer
    * @param thorough keep trying routes that have fallen far behind, for a full report
    */
  def measure(time: (Route, Int) => Option[Double], decoding: Double = 0.0, most: Int = Ladder.last, thorough: Boolean = false, rowsThrough: Int = 0): Measured =
    final case class Walk(trying: Seq[Route], sizes: Vector[(Int, Option[Route])], samples: Vector[Sample])
    // A precision constraint at small sizes says nothing about speed above it.
    // Start the timed comparison with every candidate still available.
    val fixed = Option.when(rowsThrough > 0)(rowsThrough -> Some(Route.RowWise)).toVector
    val sizes = Ladder.dropWhile(_ <= rowsThrough).takeWhile(_ <= most)
    val walked = sizes.foldLeft(Walk(Route.values.toSeq, fixed, Vector.empty)) { (walk, rows) =>
      // With one route left there is nothing to compare, and it has the rest of the ladder.
      val alone   = Option.when(walk.trying.sizeIs == 1 && !thorough)(walk.trying.head)
      val samples = if alone.isDefined then Seq.empty else walk.trying.flatMap(route => time(route, rows).map(Sample(route, rows, _)))
      // Given up by what a route costs with the decoding: without it float16 only gains.
      def whole(s: Sample)  = if s.route == Route.Float16 then s.seconds + decoding else s.seconds
      def behind(s: Sample) = samples.exists(other => other.route.ordinal > s.route.ordinal && whole(s) > whole(other) * GivenUpAt)
      val kept              = if thorough || samples.isEmpty then walk.trying else samples.filterNot(behind).map(_.route)
      Walk(kept, walk.sizes :+ (rows -> alone), walk.samples ++ samples)
    }
    Measured(walked.samples, walked.sizes, decoding)
