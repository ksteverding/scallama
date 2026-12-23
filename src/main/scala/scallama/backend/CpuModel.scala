package scallama.backend

import scallama.VectorModule
import scallama.cpu.DenseProducts
import scallama.gguf.TensorInfo
import scallama.model.Architecture

/** How a model's weights are multiplied on the processor backend. */
private[backend] object CpuModel:
  def forModel(family: Architecture, tensors: Iterable[TensorInfo], kv: KvCacheType, preparing: Preparing): CpuBackend =
    // GPT-OSS's dense products are written against the module; a plain dense model on the
    // reference backend is not. Experts are checked where they are registered, with the same
    // predicate `CpuExperts` uses, so a scalar routed draft does not ask for the module.
    // The weights of these mixtures of experts, decoded, would take many gigabytes on the heap: they are multiplied as stored too.
    val mapped = Set(Architecture.GptOss, Architecture.Qwen35Moe, Architecture.Qwen4, Architecture.Flint)(family)
    VectorModule.demand(VectorModule.Place.Processor(products = mapped, experts = false), "this model")
    val products = Option.when(mapped)(DenseProducts.mapped(tensors))
    CpuBackend(kv, preparing, products)
