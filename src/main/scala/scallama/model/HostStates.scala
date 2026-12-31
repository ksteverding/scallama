package scallama.model

import java.util.IdentityHashMap
import scallama.backend.{Closing, CpuBackend, DeltaMemory, KeptAfter, MemorySize, Releasable}

/** The processor's part of each recurrent state of a split model. The engine thread pairs it
  * with the device state for as long as that state is owned, including its time as a spare.
  * The identity of the state stays the same when a mark becomes a spare or a spare a mark.
  */
private[model] final class HostStates[M](cpu: CpuBackend, layers: Int, size: MemorySize):
  private val states = IdentityHashMap[M, DeltaMemory]()

  def add(state: M): Unit = states.put(state, cpu.memory(layers, size)): Unit
  def remove(state: M): Unit = states.remove(state): Unit

  private def memory(state: M): DeltaMemory =
    Option(states.get(state)).getOrElse(throw IllegalStateException("a split recurrent state has no processor memory"))

  def clear(state: M): Unit = cpu.clear(memory(state))
  def remember(from: M, to: M): Unit = cpu.remember(memory(from), memory(to))

  /** The two devices leave states after the same rows, each for the layers it runs. */
  def run(state: M, after: Vector[KeptAfter[M]]): DeltaMemory =
    val live = memory(state)
    if after.isEmpty then live
    else cpu.keepingAfter(live, after.map(k => KeptAfter(k.rows, memory(k.state))))

  /** A check owns its states together. Failure to allocate any of them releases both parts. */
  def checks(device: Releasable[Vector[M]]): Releasable[Vector[M]] =
    val both = Releasable(device.value) {
      device.value.foreach(remove)
      device.release()
    }
    Closing.constructing { take =>
      take(both)(_.release())
      device.value.foreach(add)
      both
    }
