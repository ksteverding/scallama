package scallama.cpu

import scallama.VectorModule
import scallama.gguf.TensorInfo

/** The only way to products that read the weights from the mapped file. `DenseProducts` is written
  * against the vector module, and its class does not even load without it. So a JVM without the module
  * is started again with it before the class is touched. A first start of gemma3:27b split on an RTX A4000
  * failed there with `NoClassDefFoundError`.
  */
object MappedProducts:
  def apply(tensors: Iterable[TensorInfo], minWidth: Int = 1, subject: String = "this model"): DenseProducts =
    VectorModule.demand(VectorModule.ComputePlace.Processor(products = true, experts = false), subject)
    DenseProducts.mapped(tensors, minWidth)
