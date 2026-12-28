package scallama.cuda

import scallama.backend.{MambaShape, MambaWeights}
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.GgmlType

/** Mamba-2 in direct token order, in both normal and exact arithmetic. The input projection
  * also serves as storage for the convolution and time steps. Only the two state planes
  * survive this layer.
  */
private[cuda] final class CudaMamba(kernels: Kernels):
  import Kernels.{blocks, Warp}
  private val module = kernels.load(CudaMamba.File)
  private val prepare = module.kernel("mamba_prepare")
  private val scan = module.kernel("mamba_scan")
  private val norm = module.kernel("mamba_norm")

  /** The table holds disjoint states. Offsets in both planes are counted in floats. */
  def run(rows: DevPtr, batch: Seq[Recurrent.Run], table: DevPtr, slot: Int, weights: MambaWeights[DevWeight],
      shape: MambaShape, eps: Float, out: DevPtr): Unit =
    import shape.*
    val first = batch.head.row0
    val count = batch.last.row0 + batch.last.n - first
    prepare.launch(blocks(mixedDim + heads, 256), batch.size, 256)(
      rows, table, slot.toLong * memory.window, weights.taps.ptr, weights.bias.ptr, weights.dtBias.ptr, inner, mixedDim, heads)
    scan.launch(blocks(inner, 4), batch.size, 4 * Warp)(
      rows, table, slot.toLong * memory.matrices, weights.a.ptr, weights.d.ptr, inner, heads, groups, state, out)
    norm.launch(groups * count, 1, 4 * Warp)(out.floats(first.toLong * inner), weights.gain.ptr, groups, groupDim, eps)

private[cuda] object CudaMamba:
  val File = KernelCache.Input("mamba.cu")

  def check(runs: Seq[Recurrent.Run], slot: Int, w: MambaWeights[DevWeight], shape: MambaShape): Unit =
    def fits(s: Recurrent.State) = slot >= 0 && slot < s.layers &&
      s.inputBytes == 4L * shape.memory.window && s.mapBytes == 4L * shape.memory.matrices
    require(runs.forall(r => fits(r.state) && r.state.after.forall(k => fits(k.state))), "incompatible Mamba state")
    def floats(a: DevWeight, n: Int) = a.tpe == GgmlType.F32 && a.rows.toLong * a.cols == n
    require(floats(w.taps, shape.mixedDim * shape.kernel) && floats(w.bias, shape.mixedDim) &&
      floats(w.dtBias, shape.heads) && floats(w.a, shape.heads) && floats(w.d, shape.heads) && floats(w.gain, shape.inner),
      "Mamba needs F32 convolution, time steps, decay, skip and gain of matching size")
