package scallama.server

import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}
import scala.annotation.tailrec
import scallama.ServingHeap

/** Claims cover the peak representation, including future allocations. Admission
  * and response construction share live heap headroom. Responses have a separate
  * aggregate ceiling so a large successful reply leaves room for other uploads.
  */
private[scallama] final class ServingBudget(heap: ServingHeap = ServingHeap.live, responseLimit: Long = Long.MaxValue, preparationLimit: Long = Long.MaxValue,
    requestPreparation: Long = Long.MaxValue):
  private val claims = AtomicReference(Map.empty[Reservation, Long])

  final class Reservation private[ServingBudget] (val response: Boolean):
    claims.updateAndGet(_.updated(this, 0L)): Unit

    def reserve(bytes: Long)(refused: Long => Refusal): Either[Refusal, Unit] = change(bytes, collect = true).left.map(refused)

    /** A worker may grow a generated result between passes. It neither waits on an
      * HTTP owner nor requests collection. A concurrent release invalidates its snapshot.
      */
    def grow(bytes: Long): Boolean = change(bytes, collect = false).isRight

    @tailrec private def change(bytes: Long, collect: Boolean): Either[Long, Unit] =
      val held = claims.get()
      val previous = held.getOrElse(this, 0L)
      val taken = held.valuesIterator.sum - previous
      val other = held.iterator.collect { case (r, size) if r.response == response && r != this => size }.sum
      val limit = if response then responseLimit else preparationLimit
      val perRequest = if response then responseLimit else requestPreparation
      val ceiling = (limit - other).min(perRequest)
      val needsHeap = held.contains(this) && bytes > previous && bytes <= ceiling
      val free = if collect then heap.available(room => !needsHeap || bytes <= room - taken) else heap.headroom
      val room = (free - taken).min(ceiling).max(0L)
      if !held.contains(this) || bytes < 0 || (bytes > previous && bytes > room) then Left(room)
      else if claims.compareAndSet(held, held.updated(this, bytes)) then Right(())
      else change(bytes, collect)

    def release(): Unit = { claims.updateAndGet(_ - this); () }

  def preparation(): Reservation = Reservation(response = false)

  def during[A](work: Reservation => A): A =
    val reservation = Reservation(response = true)
    val owners = AtomicInteger(1)
    def drop(): Unit = if owners.decrementAndGet() == 0 then reservation.release()
    try scallama.ResponseMemory.withClaim(() => { owners.incrementAndGet(); () => drop() })(work(reservation))
    finally drop()
