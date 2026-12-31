package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import scallama.backend.{Closing, HostMemory, KvLayout, KvLost, MemorySize, Spilled, WindowRows}
import scala.util.control.NonFatal
import CudaBackend.DevKv

/** Copies of ranges of device memory in host memory, until they are closed. */
private final class HostRows private (driver: Driver, scope: Arena, parts: Seq[MemorySegment]) extends AutoCloseable:
  def upload(to: Seq[(DevPtr, Long)]): Unit =
    for ((at, _), part) <- to.zip(parts) if part.byteSize() > 0 do driver.upload(at, part)
  def close(): Unit = scope.close()

private object HostRows:
  def apply(driver: Driver, from: Seq[(DevPtr, Long)]): HostRows = Closing.constructing { take =>
    val scope = take(Arena.ofConfined())(_.close())
    new HostRows(driver, scope, from.map { (at, bytes) =>
      val part = scope.allocate(Math.max(bytes, 1L), 64L).asSlice(0, bytes)
      if bytes > 0 then driver.download(at, part)
      part
    })
  }

  /** Copies `from` out to the host where the host has room, has the owner give the device
    * memory back, and brings the copies to the locations that `places` returns for what `make` makes.
    */
  private def stow[S, A](driver: Driver, from: Seq[(DevPtr, Long)])(giveBack: => Unit)(make: S => A, release: A => Unit)(places: A => Seq[(DevPtr, Long)]): Option[Spilled[S, A]] =
    Option.when(HostMemory.has(from.map(_._2).sum) && PinnedExperts.leaves(from.map(_._2).sum)) {
      val host = HostRows(driver, from)
      try giveBack
      catch case NonFatal(error) =>
        host.close()
        throw KvLost("failed to give back device memory whose rows were copied to the host", error)
      new Spilled[S, A]:
        val bytes: Long = from.map(_._2).sum
        def back(size: S): A =
          val made = Closing.constructing { take =>
            val made = take(make(size))(release)
            host.upload(places(made))
            made
          }
          close()
          made
        def close(): Unit = host.close()
    }

  /** The first `rows` rows of every layer of a cache, or all of a ring that has wrapped around. */
  def stowed(driver: Driver, caches: CacheStorage, cache: DevKv, rows: Int): Option[Spilled[KvLayout, DevKv]] =
    stow(driver, caches.places(cache, rows))(caches.release(cache))(caches.allocate, caches.release)(caches.places(_, rows))

  /** What the windowed layers of `cache` hold of the positions before `end` (`Backend.windowRows`).
    * Each plane's rows are in one piece in the order of the positions. Several sequences can hold
    * them, and the last holder gives them up on whatever thread closes it.
    */
  def window(driver: Driver, caches: CacheStorage, cache: DevKv, end: Int): Option[WindowRows[DevKv]] =
    val sizes = caches.windowed(cache, end).map(_.map(_(1)).sum)
    Option.when(HostMemory.has(sizes.sum) && PinnedExperts.leaves(sizes.sum)) {
      Closing.constructing { take =>
        val scope  = take(Arena.ofShared())(_.close())
        val planes = sizes.map(size => scope.allocate(Math.max(size, 1L), 64L).asSlice(0, size))
        /** Copies between the planes and where `of` has their rows, range by range. */
        def each(of: DevKv)(copy: (DevPtr, MemorySegment) => Unit): Unit =
          for (plane, stretches) <- planes.zip(caches.windowed(of, end)) do
            stretches.foldLeft(0L) { case (done, (at, size)) =>
              if size > 0 then copy(at, plane.asSlice(done, size))
              done + size
            }: Unit
        each(cache)(driver.download)
        new WindowRows[DevKv]:
          val bytes: Long = sizes.sum
          def into(to: DevKv): Unit = each(to)(driver.upload)
          def close(): Unit = scope.close()
      }
    }

  /** The first `part` of what each layer keeps in `state`. */
  def stowed(driver: Driver, memories: Recurrent, state: Recurrent.State, part: MemorySize): Option[Spilled[MemorySize, Recurrent.State]] =
    def places(s: Recurrent.State) = (0 until s.layers).flatMap(l => Seq((s.maps + l * s.mapBytes) -> part.matrices * 4L, (s.inputs + l * s.inputBytes) -> part.window * 4L))
    stow(driver, places(state))(memories.release(state))(memories.state(state.layers, _), memories.release)(places)
