package scallama.cuda

import scallama.backend.Tunable
import scallama.cuda.Calibration.{Measured, Route}
import scallama.cuda.Products.Shape

/** The route of a batch with more requests than one launch of the kernels for a few rows
  * can take, as it was tried while serving (`scallama tune`).
  *
  * Which way multiplies a matrix with a batch is measured at load for every shape
  * (`Calibration`): the row-wise kernels (which take sixteen rows in one launch of their
  * tiles, or eight at a time), the tensor cores in tiles or in larger tiles, or cuBLAS on
  * float16. That measurement is a short test at load, and a short test is not serving: on
  * an RTX A4000 sixteen requests together on qwen3:0.6b made 5.8% more with every batch
  * forced to the row-wise kernels than with the plan. So for every shape the route of the batch
  * of `AtWork` requests is a choice that can be tried while serving. What was faster is
  * used in place of the plan from the next start on, for as many rows as the plan's step
  * for that number of requests covers.
  *
  * @param remembered where what was tried is kept between runs
  */
private final class BatchRoutes(remembered: Option[Remembered]):
  import BatchRoutes.*

  // What was tried while serving, by shape and the number of requests it was tried for.
  private val taken = scala.collection.mutable.HashMap.empty[(Shape, Int), Route]
  // What was taken from that table in this run, to be kept.
  private val fresh = scala.collection.mutable.HashSet.empty[(Shape, Int)]

  private final case class Layout(key: String, current: () => Boolean)
  private val layout = scala.collection.mutable.Map.empty[Shape, Layout]
  private def available(shape: Shape) = layout.get(shape).forall(_.current())
  private def record(shape: Shape, many: Int) = kept(shape, many) + layout.get(shape).fold("")(l => s" ${l.key}")

  /** Snapshot actual residency after pinning. Giving the cache back invalidates the
    * snapshot for the rest of this load. Never save a comparison across that change.
    */
  def installed(shapes: Seq[Shape], weights: Seq[(CudaBackend.DevWeight, Long)], cache: DecodedWeights, shared: Boolean): Unit =
    val bytes = cache.heldBytes
    val room = bytes - cache.forGood
    val residency = weights.groupBy(entry => Shape.of(entry._1)).map { (shape, group) =>
      val pinned = group.count((w, _) => cache.holds(w.ptr))
      val rotates = shared && scallama.Sizes.aligned(group.head._2, WeightSlabs.Alignment) <= room
      shape -> s"pinned=$pinned/${group.size} rotating=$rotates"
    }
    recall(shapes, residency, () => cache.heldBytes == bytes)

  /** Takes what an earlier run tried while serving for these shapes. */
  def recall(shapes: Seq[Shape], residency: Map[Shape, String] = Map.empty, current: () => Boolean = () => true): Unit =
    residency.foreach((shape, key) => layout(shape) = Layout(key, current))
    for
      shape   <- shapes
      many    <- AtWork
      store   <- remembered
      written <- store(record(shape, many))
      route   <- Route.values.find(_.name == written)
    do taken((shape, many)) = route

  /** What was tried while serving for a batch of `n` rows of a matrix of `shape`, if anything. */
  def route(shape: Shape, n: Int): Option[Route] = covering(n).filter(_ => available(shape)).flatMap(many => taken.get((shape, many)))

  /** The choices that can be tried while serving: for every shape whose plan was measured
    * as far as one of `AtWork`, every route that exists for it. No route is left out
    * because of what the short test at load timed. That test is what these trials check, and
    * it can mislead here as well.
    * (gemma3:4b on an RTX A4000: the row-wise kernels were 1.5 times as slow as the larger
    * tiles in the short test for the matrices of 2,048 x 2,560, and 2.9% faster with
    * sixteen requests while serving.) A route costs `tune` two timed runs of three seconds.
    *
    * @param ways     the routes that exist for a shape and so many rows, as they are taken
    * @param standing the route that stands for a shape and so many rows
    */
  def tunables(shapes: Seq[(Shape, Measured)], ways: (Shape, Int) => Seq[Route], standing: (Shape, Int) => Route): Seq[Tunable] =
    for
      (shape, measured) <- shapes
      many              <- AtWork
      if measured.sizes.exists(_(0) == many)
    yield
      val stands = standing(shape, many)
      Tunable(said(shape), many, (stands +: ways(shape, many)).distinct.map(_.described), stands.described)

  /** Takes `way` for `what` with `many` requests together, if `what` is one of `shapes`
    * as `tunables` names them. Returns whether it was.
    */
  def take(what: String, many: Int, way: String, shapes: Seq[Shape]): Boolean =
    shapes.find(said(_) == what).fold(false) { shape =>
      for route <- Route.values.find(_.described == way) do take(shape, many, route): Unit
      true
    }

  /** Marks the selection for persistence and gives the override it replaced, if any. */
  def take(shape: Shape, many: Int, route: Route): Option[Route] =
    fresh += ((shape, many))
    taken.put((shape, many), route)

  /** Keeps what was taken while serving in this run for the next start. That includes a
    * route that was tried against the others and stood: it stood while serving, which a
    * trial at the next load does not show. (The ways for a few rows are kept the same way,
    * `RowProducts`.)
    */
  def keep(): Unit =
    for key @ (shape, many) <- fresh if available(shape); store <- remembered; route <- taken.get(key) do store(record(shape, many)) = route.name
    fresh.clear()

  /** What was tried while serving for `shape`, as one would say it, or nothing. */
  def described(shape: Shape): String =
    val tried = AtWork.toSeq.flatMap(many => route(shape, many).map(route => s"${route.described} for $many rows"))
    if tried.isEmpty then "" else tried.mkString("; measured while serving requests: ", ", ", "")

private object BatchRoutes:
  /** The numbers of requests together whose batch has its route tried while serving:
    * sixteen, which the kernels for a few rows take in one launch of their tiles or in two
    * launches of eight.
    */
  val AtWork: IArray[Int] = IArray(16)

  /** The number in `AtWork` whose step of the plan holds a batch of `n` rows: the rows
    * above the step of the plan's ladder below it, up to it (thirteen to sixteen for
    * sixteen).
    */
  def covering(n: Int): Option[Int] =
    AtWork.find(many => n <= many && n > Calibration.Ladder.filter(_ < many).lastOption.getOrElse(Kernels.MaxRowsPerPass))

  /** A shape, as `tunables` names it. */
  def said(shape: Shape): String = s"${shape.tpe} matrices of ${shape.rows} x ${shape.cols}, a batch"

  /** The key under which the route tried while serving for `shape` and `many` requests is
    * kept. Keep this spelling byte for byte to read earlier measurements.
    */
  def kept(shape: Shape, many: Int): String = s"product ${shape.tpe} ${shape.rows} ${shape.cols}, $many rows, at work"
