package scallama

import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}
import scala.annotation.tailrec
import scala.util.Using
import scala.util.control.NonFatal
import scallama.backend.{Backend, MemoryFault}
import scallama.cuda.{CudaError, DenseBoundary, DenseBudget}
import scallama.model.DenseRequest

/** The backend, including its constructor, belongs to one attempt to load the model. */
private[scallama] object DenseLoading:
  final class Capacity(cause: Throwable) extends RuntimeException(cause.getMessage, cause)

  private final class BudgetRefusal(message: String, cause: Throwable) extends IllegalArgumentException(message, cause)

  /** Only the geometry is probed here. No probe constructs a Transformer or uploads weights. */
  def explicit[A](positions: Int, slots: Int, least: Int = 1)(plan: Int => A): A =
    try plan(positions)
    catch case first: Capacity if first.getSuppressed.isEmpty =>
      val largest = DenseBudget.largestContext(least - 1, positions - 1) { n =>
        try { plan(n); true }
        catch case e: Capacity if e.getSuppressed.isEmpty => false
      }
      val fit = if largest < least then "No positive context fits" else s"Largest fitting --context $largest"
      throw BudgetRefusal(s"--context $positions does not fit. $fit for $slots slot(s). ${first.getMessage}", first)

  final case class Boundary(count: Int, context: Int, movable: Boolean, planned: Boolean = true)
  private val current = ScopedValue.newInstance[AtomicReference[Option[Boundary]]]()
  def selected(count: Int, context: Int, movable: Boolean = true): Unit =
    if current.isBound then current.get().set(Some(Boundary(count, context, movable)))

  /** A budget refusal before selection still belongs to this candidate's context and layer policy. */
  def planning(r: DenseRequest): Unit =
    if current.isBound then current.get().set(Some(Boundary(r.forced.getOrElse(r.minimum), r.positions, r.forced.isEmpty, planned = false)))

  /** Read device headroom while the failed constructor still owns the driver context. */
  def opening[A](free: => Option[Long], integrated: Boolean = false)(build: => A): A =
    try build
    catch case NonFatal(error) if shortage(error) =>
      val available = try free
      catch
        case CudaError.Terminal(fault) =>
          fault.addSuppressed(error)
          throw fault
        case NonFatal(_) => None
      val room = available.fold("free memory unavailable")(n => f"${n / 1e6}%.0f MB free")
      val hint = if integrated then "The GPU shares RAM with the host." else "Another program may hold memory on the card (see nvidia-smi)."
      throw CudaError(s"Cannot open the CUDA backend ($room). ${error.getMessage}\n$hint", outOfMemory = true).initCause(error)

  private enum Failure:
    case Budget, Allocation

  private final case class Retry(minimum: Int = 0, limit: Option[Int] = None, step: Int = 1,
      comparisons: Int = 0, floor: Int = 0, lastSelected: Int = 0):
    def ceiling(context: Int, automatic: Boolean): Option[Int] =
      if automatic then Some(limit.fold(context)(_.min(context))) else limit

    def resumeAt(b: Boundary, automatic: Boolean): Retry =
      copy(minimum = b.count, floor = b.count, lastSelected = if b.planned then b.count else lastSelected,
        limit = ceiling(b.context, automatic))

  private final class Attempt(state: Retry, initial: Int, layers: => Int, automatic: Boolean):
    private val progress = AtomicReference(Option.empty[Boundary])
    private val completed = new AtomicBoolean
    private val opened = AtomicReference(Option.empty[Backend])

    def run(loading: => Boolean)(open: (Int, Option[Int]) => Backend)(serve: (Backend, () => Unit, Option[Int]) => Unit): Option[Retry] =
      try
        ScopedValue.where(current, progress).run { () =>
          val backend = open(state.minimum, state.limit)
          opened.set(Some(backend))
          using(backend) { (b, close) =>
            serve(b, close, state.limit)
            completed.set(true)
          }
        }
        None
      catch
        case e: DenseBoundary.Reopen if loading && e.getSuppressed.isEmpty && state.comparisons < 12 =>
          val next = progress.get().filter(b => shortage(e) && b.count > 0).fold(state)(state.resumeAt(_, automatic))
          Some(next.copy(comparisons = state.comparisons + 1))
        // A geometric jump can overshoot the host heap or the last stageable layer.
        // That refusal came from the budget only. Try the skipped boundaries at this same context.
        case e @ (_: BudgetRefusal | _: Capacity) if loading && e.getSuppressed.isEmpty && state.minimum > state.floor =>
          Some(state.copy(minimum = state.floor, step = 1))
        case e: Capacity if loading && e.getSuppressed.isEmpty => Some(retry(e, Failure.Budget))
        case e: LoadParts.WithoutPartner if e.getSuppressed.isEmpty =>
          val boundary = progress.get().filter(b => b.count > 0 && (shortage(e) || state.limit.isDefined))
          if boundary.isDefined then throw LoadParts.WithoutPartner(e.getCause, boundary) else throw e
        case NonFatal(e) if !completed.get() && loading && shortage(e) => Some(retry(e, Failure.Allocation))

    private def retry(error: Throwable, failure: Failure): Retry =
      if failure == Failure.Allocation && opened.get().isEmpty && !progress.get().exists(_.planned) then throw error
      val lastLayer = layers
      val failed = progress.get().getOrElse(Boundary(state.minimum, state.limit.getOrElse(initial), movable = lastLayer > 0, planned = false))
      if opened.get().isEmpty && failed.count == 0 && !failed.movable then throw error
      val next = opened.get().fold(Option.when(failed.movable && failed.count < lastLayer)(state.minimum + 1))(_.moreDenseLayers)
        .filter(_ => failed.count < lastLayer)
      val viable = if failure == Failure.Allocation && failed.planned then failed.count else state.lastSelected
      next match
        case Some(count) if failure == Failure.Allocation =>
          val minimum = (count.toLong.max(failed.count.toLong + 1) + state.step - 1).min(lastLayer).toInt
          if minimum <= failed.count then throw error
          state.copy(minimum = minimum, lastSelected = viable, floor = count.max(failed.count + 1),
            limit = state.ceiling(failed.context, automatic), step = (2L * state.step).min(lastLayer.max(1)).toInt)
        case _ if canShorten(failure) =>
          if failed.context <= 1 then throw IllegalArgumentException(s"No dense split fits even one position per slot. ${error.getMessage}", error)
          // The host may have rejected the proposed minimum before a split was selected.
          val boundary = if failed.movable then viable else failed.count
          state.copy(minimum = boundary, floor = boundary, lastSelected = viable, step = 1, limit = Some(failed.context / 2))
        case _ => throw error

    private def canShorten(failure: Failure): Boolean =
      automatic && (failure == Failure.Budget || opened.get().exists(_.splitting) || progress.get().exists(b => b.count > 0 || b.movable))

  def place(initial: Int, loading: => Boolean, layers: => Int, automatic: Boolean = true, resume: Option[Boundary] = None)
      (open: (Int, Option[Int]) => Backend)(serve: (Backend, () => Unit, Option[Int]) => Unit): Unit =
    @tailrec def attempt(state: Retry): Unit =
      Attempt(state, initial, layers, automatic).run(loading)(open)(serve) match
        case Some(s) =>
          if s.comparisons == state.comparisons then
            Console.err.println(s"Dense allocation retry at a minimum of ${s.minimum} processor layers and ${s.limit.getOrElse(initial)} positions per slot.")
          attempt(s)
        case None => ()
    val start = Retry()
    val first = resume.fold(start)(start.resumeAt(_, automatic))
    DenseBoundary.comparing(attempt(first))

  /** Moving work to the processor can relieve only a device shortage. */
  def shortage(error: Throwable): Boolean = MemoryFault.shortage(error).exists {
    case _: CudaError => true
    case _ => false
  }

  def apply(first: => Backend, open: Int => Backend, loading: => Boolean)(serve: Backend => Unit): Unit =
    place(1, loading, Int.MaxValue, automatic = false)((n, _) => if n == 0 then first else open(n))((b, _, _) => serve(b))

  def using[A](backend: Backend)(serve: (Backend, () => Unit) => A): A =
    val closed = new AtomicBoolean()
    def release(): Unit = if closed.compareAndSet(false, true) then backend.close()
    Using.resource[AutoCloseable, A](() => release())(_ => serve(backend, release))
