package scallama.server

import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}
import scala.annotation.tailrec
import scallama.{ResponseMemory, ServingHeap}

/** A claim covers the peak memory the representation takes, including allocations made
  * later. Admission and response construction share the headroom of the live heap.
  * Responses have a separate total ceiling, so a large successful reply leaves room for
  * other uploads.
  */
private[scallama] final class ServingBudget(heap: ServingHeap = ServingHeap.live, responseLimit: Long = Long.MaxValue, preparationLimit: Long = Long.MaxValue,
    requestPreparation: Long = Long.MaxValue):
  private val claims = AtomicReference(Map.empty[Reservation, Long])

  private enum Kind:
    case Response, Preparation

  final class Reservation private[ServingBudget] (private val kind: Kind):
    claims.updateAndGet(_.updated(this, 0L)): Unit

    def reserve(bytes: Long)(refused: Long => HttpError): Either[HttpError, Unit] = change(bytes, collect = true).left.map(refused)

    /** A worker may grow a generated result between passes. It does not wait on an HTTP
      * owner and does not request garbage collection. A release at the same time
      * invalidates its snapshot.
      */
    def grow(bytes: Long): Boolean = change(bytes, collect = false).isRight

    @tailrec private def change(bytes: Long, collect: Boolean): Either[Long, Unit] =
      val held = claims.get()
      val previous = held.getOrElse(this, 0L)
      val taken = held.valuesIterator.sum - previous
      val other = held.iterator.collect { case (r, size) if r.kind == kind && r != this => size }.sum
      val limit = if kind == Kind.Response then responseLimit else preparationLimit
      val perRequest = if kind == Kind.Response then responseLimit else requestPreparation
      val ceiling = (limit - other).min(perRequest)
      val needsHeap = held.contains(this) && bytes > previous && bytes <= ceiling
      val free = if collect then heap.available(room => !needsHeap || bytes <= room - taken) else heap.headroom
      val room = (free - taken).min(ceiling).max(0L)
      if !held.contains(this) || bytes < 0 || (bytes > previous && bytes > room) then Left(room)
      else if claims.compareAndSet(held, held.updated(this, bytes)) then Right(())
      else change(bytes, collect)

    def release(): Unit = claims.updateAndGet(_ - this): Unit

  def preparation(): Reservation = Reservation(Kind.Preparation)

  def during[A](work: Reservation => A): A =
    val reservation = Reservation(Kind.Response)
    val owners = AtomicInteger(1)
    def drop(): Unit = if owners.decrementAndGet() == 0 then reservation.release()
    def claim(): () => Unit =
      owners.incrementAndGet()
      () => drop()
    try ResponseMemory.withClaim(claim)(work(reservation))
    finally drop()
