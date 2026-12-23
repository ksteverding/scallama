package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import scallama.backend.{Closing, HostMemory, KvLayout, KvLost, MemorySize, Stowed}
import scala.util.control.NonFatal
import CudaBackend.DevKv

/** Copies of stretches of device memory in host memory, until they are closed. */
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

  /** Copies `from` out where the host has room, has the owner give the device memory back, and
    * brings the copies to where `places` finds them in what `make` makes.
    */
  private def stow[S, A](driver: Driver, from: Seq[(DevPtr, Long)])(giveBack: => Unit)(make: S => A, release: A => Unit)(places: A => Seq[(DevPtr, Long)]): Option[Stowed[S, A]] =
    Option.when(HostMemory.has(from.map(_._2).sum) && PinnedExperts.leaves(from.map(_._2).sum)) {
      val host = HostRows(driver, from)
      try giveBack
      catch case NonFatal(error) =>
        host.close()
        throw KvLost("failed to give back device memory whose rows were copied to the host", error)
      new Stowed[S, A]:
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

  /** The first `rows` rows of every layer of a cache, or all of a ring that has gone round. */
  def stowed(driver: Driver, caches: CacheStorage, cache: DevKv, rows: Int): Option[Stowed[KvLayout, DevKv]] =
    stow(driver, caches.places(cache, rows))(caches.release(cache))(caches.allocate, caches.release)(caches.places(_, rows))

  /** The first `part` of what each layer keeps in `state`. */
  def stowed(driver: Driver, memories: Recurrent, state: Recurrent.State, part: MemorySize): Option[Stowed[MemorySize, Recurrent.State]] =
    def places(s: Recurrent.State) = (0 until s.layers).flatMap(l => Seq((s.maps + l * s.mapBytes) -> part.matrices * 4L, (s.inputs + l * s.inputBytes) -> part.window * 4L))
    stow(driver, places(state))(memories.release(state))(memories.state(state.layers, _), memories.release)(places)
