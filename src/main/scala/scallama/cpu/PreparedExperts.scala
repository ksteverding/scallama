package scallama.cpu

import java.lang.foreign.Arena
import scallama.backend.CpuBackend.ExpertSet
import scallama.gguf.TensorInfo

/** Load-time copy for the CPU expert kernel. The caller owns the arena and may close it
  * after the last call to `layer`. The original mapping supplies full-precision products.
  */
final class PreparedExperts private[cpu](val original: ExpertSet, private[cpu] val packed: Option[ExpertSet])

object PreparedExperts:
  def apply(weights: ExpertSet, shared: Arena): PreparedExperts =
    val eligible = weights.bias.isEmpty && weights.matrices.forall(QuantizedInput.supported) &&
      weights.dim % 256 == 0 && weights.hidden % 256 == 0
    def prepare(t: TensorInfo): TensorInfo =
      val blocks = t.elems / 256
      val data = shared.allocate(Math.multiplyExact(blocks, ExpertPacking.stride(t.tpe).toLong), 64)
      ExpertPacking.blocks(t, 0, blocks, data)
      t.copy(data = data)
    // Where both fields refer to one tensor, the copy keeps that property.
    def prepared = if weights.fused || weights.ungated then
        val both = prepare(weights.gate)
        weights.copy(gate = both, up = both, down = prepare(weights.down))
      else weights.copy(gate = prepare(weights.gate), up = prepare(weights.up), down = prepare(weights.down))
    new PreparedExperts(weights, Option.when(eligible)(prepared))
