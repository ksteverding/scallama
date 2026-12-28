package scallama.backend

import scallama.VectorModule
import scallama.cpu.DenseProducts
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{Architecture, GroupedValues}

/** How a model's weights are multiplied on the CPU backend. */
private[backend] trait CpuModel:
  private[scallama] def forModel(family: Architecture, file: GgufFile, kv: KvCacheType, preparing: Preparing): CpuBackend =
    forModel(family, file.tensors.values, kv, preparing, GroupedValues.enabled(file))

  private[scallama] def forModel(family: Architecture, tensors: Iterable[TensorInfo], kv: KvCacheType, preparing: Preparing,
      grouped: Boolean = false): CpuBackend =
    // GPT-OSS's dense products are written to use the vector module. A plain dense model
    // on the reference backend is not. Experts are checked where they are registered, with
    // the same predicate `CpuExperts` uses, so a scalar routed draft does not ask for the
    // module. Decoding the whole of Bonsai 2.5 27B or a large mixture of experts would take
    // many gigabytes of heap.
    val mapped = grouped || Set(Architecture.GptOss, Architecture.Qwen35Moe, Architecture.Qwen4, Architecture.NemoChonk, Architecture.NemotronHMoe, Architecture.Flint, Architecture.Lfm2Moe)(family)
    VectorModule.demand(VectorModule.Place.Processor(products = mapped, experts = false), "this model")
    val products = Option.when(mapped)(DenseProducts.mapped(tensors))
    if family != Architecture.NemoChonk && family != Architecture.NemotronHMoe then CpuBackend(kv, preparing, products)
    else new CpuBackend(kv, preparing, products):
      // The memory for the layers' states is allocated before the KV cache. A size that does not
      // fit is refused while the old memory is still intact, so the session can try a smaller one.
      override def memory(layers: Int, size: MemorySize): Memory =
        val bytes = 4L * (layers * (size.matrices.toLong + size.window) + size.history)
        if !HostMemory.kvRoom()(bytes) then throw StateTooLarge(family.id, bytes)
        super.memory(layers, size)

      override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
        val via = NemoParking(shape, kvFormat, budget)
        Either.cond(via.pageBytes > 0 && via.pageBytes <= Int.MaxValue, via, s"${family.id} needs a page of attention rows that fits on the heap")

  private final class StateTooLarge(name: String, bytes: Long) extends RuntimeException(s"$name needs $bytes more bytes for layer state") with MemoryFault:
    val outOfMemory = true
    val terminal = false
