package scallama.cuda

import scallama.backend.Measuring

/** The fastest way to multiply a weight matrix by a batch, for each number of rows.
  *
  * Row-wise kernels do well on a few rows. Larger batches can use tensor cores with packed
  * weights and integer or float16 inputs. cuBLAS needs float16 copies of the weights, and
  * those copies may already be on the GPU. Which way takes over from the others depends on
  * the device and on the matrix, so the engine measures it when a model has been loaded; it
  * is not written down.
  */
private object Calibration:

  /** The ways to multiply, in the order in which they become faster as batches grow. Each way
    * scales better with the number of rows than the way before it.
    */
  enum Route(val described: String, val name: String):
    case RowWise extends Route("row-wise kernels", "rows")
    case Tiled extends Route("tensor cores", "tiles")
    case Laid extends Route("tensor cores in larger tiles", "larger-tiles")
    case HalfTiles extends Route("packed Q4_K with float16 inputs", "half-tiles")
    case Float16 extends Route("float16", "float16")

    def usesHalfInput: Boolean = this == HalfTiles || this == Float16

  /** `route` for batches of up to `rows` rows. */
  final case class Choice(rows: Int, route: Route)

  /** The route for every batch size. The choices are sorted by ascending size, and the last
    * choice also covers every larger size.
    */
  final case class Plan(choices: Seq[Choice]):
    def route(rows: Int): Route = choices.find(_.rows >= rows).orElse(choices.lastOption).fold(Route.Float16)(_.route)

    /** The plan in words, with neighbours of the same route joined. */
    def described: String =
      val joined = choices.foldRight(List.empty[Choice])((choice, rest) => if rest.headOption.exists(_.route == choice.route) then rest else choice :: rest)
      joined.init.map(c => s"${c.route.described} up to ${c.rows} rows").appended(s"${joined.last.route.described} beyond").mkString(", ")

  object Plan:
    /** The plan without a measurement: tensor cores up to `tiledRows` rows if `tiledRows` is
      * greater than 0 (in larger tiles, where a matrix has them), and float16 from there on.
      */
    def unmeasured(tiledRows: Int): Plan =
      Plan(Option.when(tiledRows > 0)(Choice(tiledRows, Route.Laid)).toSeq :+ Choice(Int.MaxValue, Route.Float16))

  final case class Sample(route: Route, rows: Int, seconds: Double, scatter: Double = 0.0)

  /** What was measured for one matrix.
    *
    * It holds every route at the sizes where it was tried, float16 on weights that are float16
    * already, and the time that decoding the weights takes. A batch that finds the decoded
    * form of its weights kept has a plan of its own. Without the decoding, float16 is the
    * fastest way much earlier.
    *
    * @param sizes the sizes that were tried, each with the route that had it to itself where
    *              nothing was timed any more
    */
  final case class Measured(samples: Seq[Sample], sizes: Seq[(Int, Option[Route])], decoding: Double):
    private def seconds(sample: Sample, share: Double, foreseen: Boolean): Double =
      if sample.route == Route.Float16 then sample.seconds + share * decoding + (if foreseen && sample.rows <= Kernels.MaxTileRows then Aside else 0.0)
      else sample.seconds

    /** The fastest route for every size.
      *
      * @param share how much of the decoding a batch has to bear: all of it (1) if the
      *              weights are decoded for this batch alone; none (0) if their float16 form
      *              is already on the GPU; or one part in that many if that many batches go
      *              through the weights one after the other and the form is kept from the
      *              first one on
      * @param foreseen whether a small cuBLAS call would interrupt a captured decoder pass
      */
    def plan(share: Double, foreseen: Boolean = true): Plan =
      Plan(sizes.foldLeft(Vector.empty[Choice]) { case (choices, (rows, alone)) =>
        val timed = samples.filter(_.rows == rows)
        // Timings vary: the route of the size below stays unless another route is clearly faster.
        if timed.isEmpty then choices ++ alone.map(Choice(rows, _))
        else
          val costs = timed.map(s => Trials.Timing(s.route, seconds(s, share, foreseen), s.scatter))
          choices :+ Choice(rows, Trials.preferred(costs, choices.lastOption.map(_.route).toSeq, Scatter).way)
      })

    /** As a line of text, to be kept between runs. */
    def written: String =
      val sized = sizes.map((rows, alone) => s"$rows:${alone.fold("-")(_.name)}").mkString(",")
      s"$decoding;$sized;${samples.map(s => s"${s.route.name}:${s.rows}:${s.seconds}:${s.scatter}").mkString(",")}"

    /** How much less time the batches of all sizes take together when the decoded form is
      * already on the GPU. This is what keeping it for good is worth, to be set against the
      * memory it takes.
      */
    def gain: Double = gain(foreseen = true)

    def gain(foreseen: Boolean): Double =
      sizes.map { (rows, alone) =>
        val timed = samples.filter(_.rows == rows)
        timed.map(seconds(_, 1, foreseen)).minOption.zip(timed.map(seconds(_, 0, foreseen)).minOption).fold(if alone.contains(Route.Float16) then decoding else 0.0)(_ - _)
      }.sum

  /** The measurements of one shape: those saved under `what`, or new ones, which are saved.
    * For a report everything is timed, but choices still use what was saved.
    *
    * @param priced whether the row plan was measured. Without it a new comparison with the
    *               row route would mean nothing, but a saved result still holds.
    * @param time   times the shape; its argument says whether a saved result exists
    */
  def find(what: String, known: Option[Remembered], priced: Boolean, measuring: Measuring)(time: Boolean => Measured): Option[Measured] =
    val saved = known.filterNot(_ => measuring == Measuring.Anew).flatMap(_(what)).flatMap(Measured.read)
    def timed = if priced then Trials.accepted(what)(time(saved.isDefined)) else None
    if saved.isEmpty then
      val made = timed
      for m <- made; store <- known do store(what) = m.written
      made
    else
      if measuring == Measuring.ForReport then timed: Unit
      saved

  object Measured:
    /** The measured data that `written` wrote, if the text holds it. */
    def read(text: String): Option[Measured] =
      def route(name: String) = Route.values.find(_.name == name)
      text.split(";", -1) match
        case Array(decoding, sized, sampled) =>
          val sizes = sized.split(',').toSeq.map(_.split(':') match
            case Array(rows, alone) => rows.toIntOption.map(_ -> route(alone))
            case _                  => None)
          val samples = sampled.split(',').toSeq.filter(_.nonEmpty).map(_.split(':') match
            case Array(name, rows, seconds, scatter) =>
              for r <- route(name); n <- rows.toIntOption; s <- seconds.toDoubleOption; d <- scatter.toDoubleOption if d.isFinite && d >= 0
              yield Sample(r, n, s, d)
            case Array(name, rows, seconds) => for r <- route(name); n <- rows.toIntOption; s <- seconds.toDoubleOption yield Sample(r, n, s)
            case _                          => None)
          for
            d <- decoding.toDoubleOption if sizes.nonEmpty && sizes.forall(_.isDefined) && samples.forall(_.isDefined)
            timed = samples.flatten
            rungs = sizes.flatten
            if rungs.forall((rows, alone) => alone.isDefined || timed.exists(_.rows == rows))
          yield Measured(timed, rungs, d)
        case _ => None

  /** The batch sizes that are tried. A size between two tried sizes gets the answer of the next
    * larger size.
    */
  val Ladder: IArray[Int] = IArray(12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)

  /** A route that takes this many times as long as a route that scales better is not tried at
    * larger sizes, because it will not catch up. When the better-scaling route is the slower
    * one, it may catch up.
    */
  private[cuda] val GivenUpAt = 2.0

  /** How much two timings of the same thing may differ. */
  private[cuda] val Scatter = 0.05

  /** The extra time, in seconds, that a call of the library adds to a pass of a few rows beyond
    * the time the call was measured to take.
    *
    * A pass made of launches alone is launched to the device early, before the host reaches
    * it (`Foresight`). If one call is among the launches, the host goes through the launch
    * sequence of the whole pass while the device waits. On a large matrix this is nothing. On
    * the matrices of a small model, which every route multiplies in 10 to 40 µs, it is what
    * sixteen requests together waited for.
    */
  private val Aside = 30e-6

  /** Times every route at every size of the ladder.
    *
    * @param time     seconds that a batch of that many rows takes by a route (for float16,
    *                 without the decoding of the weights); `None` where the route does not exist
    * @param decoding seconds that decoding the weights takes
    * @param most     the largest size to try; larger batches get its answer
    * @param thorough keep trying routes that have fallen far behind, for a full report
    */
  def measure(time: (Route, Int) => Option[Double], decoding: Double = 0.0, most: Int = Ladder.last, thorough: Boolean = false, rowsThrough: Int = 0): Measured =
    ladder((ways, rows) => ways.flatMap(route => time(route, rows).map(Sample(route, rows, _))), decoding, most, thorough, rowsThrough)

  def compare(trials: Trials, queued: Int, launch: (Route, Int) => Option[() => Unit], before: Route => Unit,
              decoding: Double, most: Int, thorough: Boolean, rowsThrough: Int): Measured =
    def samples(ways: Seq[Route], rows: Int): Seq[Sample] =
      val runs = ways.flatMap(route => launch(route, rows).map(route -> _)).toMap
      val timed = trials.compare(ways.filter(runs.contains), before) { route =>
        val run = runs(route)
        scallama.loop(queued)(_ => run())
      }
      timed.map(t => Sample(t.way, rows, t.seconds / queued, t.scatter / queued))
    ladder(samples, decoding, most, thorough, rowsThrough)

  private def ladder(time: (Seq[Route], Int) => Seq[Sample], decoding: Double, most: Int, thorough: Boolean, rowsThrough: Int): Measured =
    final case class Walk(trying: Seq[Route], sizes: Vector[(Int, Option[Route])], samples: Vector[Sample])
    // A precision constraint at small sizes says nothing about speed at larger sizes.
    // The timed comparison starts with every candidate still available.
    val fixed = Option.when(rowsThrough > 0)(rowsThrough -> Some(Route.RowWise)).toVector
    val sizes = Ladder.dropWhile(_ <= rowsThrough).takeWhile(_ <= most)
    val walked = sizes.foldLeft(Walk(Route.values.toSeq, fixed, Vector.empty)) { (walk, rows) =>
      // With one route left there is nothing to compare, so that route takes the rest of the ladder.
      val alone   = Option.when(walk.trying.sizeIs == 1 && !thorough)(walk.trying.head)
      val samples = if alone.isDefined then Seq.empty else time(walk.trying, rows)
      // A route is given up based on what it costs with the decoding. Without the decoding,
      // float16 can only be faster still.
      def whole(s: Sample)  = if s.route == Route.Float16 then s.seconds + decoding else s.seconds
      def behind(s: Sample) = samples.exists(other => other.route.ordinal > s.route.ordinal && whole(s) > whole(other) * GivenUpAt)
      val kept              = if thorough || samples.isEmpty then walk.trying else samples.filterNot(behind).map(_.route)
      Walk(kept, walk.sizes :+ (rows -> alone), walk.samples ++ samples)
    }
    Measured(walked.samples, walked.sizes, decoding)
