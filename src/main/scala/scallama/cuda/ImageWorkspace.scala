package scallama.cuda

import scallama.cuda.CudaBackend.{DevBuf, DevKv}
import scala.collection.mutable

/** A staged image needs a handful of distinct activations at once. The next
  * image can reuse each one. In between a text pass can reclaim any of them.
  * Its two attention planes have the same lifetime as these activations.
  */
private[cuda] final class ImageWorkspace(arena: DeviceMemory):
  private val buffers = mutable.ArrayBuffer.empty[arena.Scratch]

  def apply[A](cache: (Long => DevPtr) => DevKv)(run: (Int => DevBuf, DevKv) => A): A =
    val slots = Iterator.from(0)
    def take(bytes: Long): DevPtr =
      val slot = slots.next()
      if buffers.size == slot then buffers += arena.scratch()
      val buffer = buffers(slot)
      // Each slot is used just once per image. The preceding image has
      // finished, so the old block can pay for a larger one.
      if buffer.capacity < bytes then buffer.discard()
      buffer(bytes)
    def floats(n: Int): DevBuf = DevBuf(take(n * 4L), Some(n.toLong))
    arena.imagePass(run(floats, cache(take)))
