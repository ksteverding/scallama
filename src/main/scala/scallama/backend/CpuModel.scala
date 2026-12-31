package scallama.backend

import scallama.VectorModule
import scallama.cpu.DenseProducts
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{Architecture, GroupedValues}

private object CpuModel:
  import Architecture.*
  /** The families whose products read the weights from the mapped file (`DenseProducts.mapped`). */
  val Mapped = Set(GptOss, Qwen35Moe, Qwen4, NemoChonk, NemotronHMoe, Flint, Lfm2Moe)

  /** The families whose layer states can be refused for their size, and parked with `NemoParking`. */
  val WithStates = Set(NemoChonk, NemotronHMoe)

  final class StateTooLarge(name: String, bytes: Long) extends RuntimeException(s"$name needs $bytes more bytes for layer state") with MemoryFault:
    val outOfMemory = true
    val terminal = false

/** How a model's weights are multiplied on the CPU backend. */
private[backend] trait CpuModel:
  private[scallama] def forModel(family: Architecture, file: GgufFile, kv: KvCacheType, preparing: StartProgress): CpuBackend =
    forModel(family, file.tensors.values, kv, preparing, grouped = GroupedValues.enabled(file))

  private[scallama] def forModel(family: Architecture, tensors: Iterable[TensorInfo], kv: KvCacheType, preparing: StartProgress,
      grouped: Boolean = false): CpuBackend =
    // GPT-OSS's dense products are written to use the vector module. A plain dense model
    // on the reference backend is not. Experts are checked where they are registered, with
    // the same predicate `CpuExperts` uses, so a scalar routed draft does not ask for the
    // module. Decoding the whole of Bonsai 2.5 27B or a large mixture of experts would take
    // many gigabytes of heap.
    val mapped = grouped || CpuModel.Mapped(family)
    VectorModule.demand(VectorModule.ComputePlace.Processor(products = mapped, experts = false), "this model")
    val products = Option.when(mapped)(DenseProducts.mapped(tensors))
    if !CpuModel.WithStates(family) then CpuBackend(kv, preparing, products)
    else new CpuBackend(kv, preparing, products):
      // The memory for the layers' states is allocated before the KV cache. A size that does not
      // fit is refused while the old memory is still intact, so the session can try a smaller one.
      override def memory(layers: Int, size: MemorySize): Memory =
        val bytes = 4L * (layers * (size.matrices.toLong + size.window) + size.history)
        if !HostMemory.kvRoom()(bytes) then throw CpuModel.StateTooLarge(family.id, bytes)
        super.memory(layers, size)

      override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
        val via = NemoParking(shape, kvFormat, budget)
        Either.cond(via.pageBytes > 0 && via.pageBytes <= Int.MaxValue, via, s"${family.id} needs a page of attention rows that fits on the heap")
