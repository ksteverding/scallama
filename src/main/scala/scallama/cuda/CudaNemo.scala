package scallama.cuda

import scallama.backend.{DeltaShape, ExpertRouting, LatentExperts, NemoOps}
import scallama.cuda.CudaBackend.{DevBuf, DevWeight}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}

/** Fixed stream coefficients and ungated experts for NemoChonk. The index is kept
  * with the sequence, and each expert set joins the cache at load.
  */
private[cuda] final class CudaNemo(card: CudaBackend) extends NemoOps[DevBuf, DevWeight, Recurrent.State]:
  require(!card.setup.packedKv, "NemoChonk attention needs native KV")
  private val attention = card.streamOps.get.nemo
  export attention.{choose, prefix}

  override def check(file: GgufFile, headDim: Int, context: Int): Unit =
    require(headDim <= 256 && context <= (1 << 24), "NemoChonk CUDA supports heads up to 256 values and positions up to 2^24")
    file.tensors.valuesIterator.foreach(CudaNemo.checkWeight)

  def router(input: DevBuf, n: Int, weight: DevWeight, scores: DevBuf): Unit =
    card.setup.products.router(input.ptr, n, weight, scores.ptr)

  private val module = card.setup.kernels.load("nemo_streams.cu")
  private val reading = module.kernel("nemo_read")
  private val writing = module.kernel("nemo_write")
  private val packing = module.kernel("nemo_pack")
  private val experts = card.setup.mixtures.nemo

  def read(state: DevBuf, first: Int, n: Int, dim: Int, weights: DevWeight, out: DevBuf): Unit =
    require(weights.tpe == GgmlType.F32)
    val count = Math.multiplyExact(n, dim)
    if count > 0 then reading.launch(Kernels.blocks(count, 256), 1, 256)(
      state.ptr.floats(first * 3L * dim), weights.ptr, out.ptr, count, dim)

  def write(state: DevBuf, first: Int, n: Int, dim: Int, mix: DevWeight, weights: DevWeight, update: DevBuf): Unit =
    require(weights.tpe == GgmlType.F32 && (mix.tpe == GgmlType.BF16 || mix.tpe == GgmlType.F32))
    val count = Math.multiplyExact(n, dim)
    if count > 0 then writing.launch(Kernels.blocks(count, 256), 1, 256)(
      state.ptr.floats(first * 3L * dim), mix.ptr, weights.ptr, update.ptr, count, dim, if mix.tpe == GgmlType.BF16 then 1 else 0)

  def pack(q: DevBuf, k: DevBuf, v: DevBuf, n: Int, shape: DeltaShape, mixed: DevBuf): Unit =
    val count = Math.multiplyExact(n, shape.mixedDim)
    if count > 0 then packing.launch(Kernels.blocks(count, 256), 1, 256)(
      q.ptr, k.ptr, v.ptr, mixed.ptr, count, shape.keyDim, shape.keyDim * shape.updates, shape.valueDim * shape.updates)

  def squaredRelu(x: DevBuf, count: Int): Unit = experts.squaredRelu(x.ptr, count)

  def register(up: TensorInfo, down: TensorInfo, bias: DevWeight, used: Int, routing: ExpertRouting): LatentExperts[DevBuf] =
    require(bias.tpe == GgmlType.F32, "NemoChonk needs F32 expert selection bias")
    val set = card.setup.expertStore.registerUngated(up, down, used)
    (x, scores, n, out) => experts.ungated(x.ptr, scores.ptr, n, set, bias.ptr, used, routing, out.ptr)

private[cuda] object CudaNemo:
  /** The small vectors, the convolution and the router go straight to float kernels.
    * The stream matrices and the indexer's signed weights have only a few values, so
    * `NemoWeights` turns them into floats from any format.
    */
  def checkWeight(t: TensorInfo): Unit =
    import GgmlType.*
    val name = t.name
    val packed =
      if t.shape.length == 1 || name.endsWith(".ssm_conv1d.weight") || name.endsWith(".ffn_gate_inp.weight") then false
      else if name.endsWith("_mix.weight") || name.endsWith(".indexer.proj.weight") then true
      else if name.endsWith("_exps.weight") then t.tpe == MXFP4
      else Set(Q8_0, Q6_K, Q4_K)(t.tpe)
    require(t.tpe == F32 || packed, s"NemoChonk on CUDA does not support ${t.tpe} for $name")
