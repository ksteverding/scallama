package scallama.cuda

import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.{GgufFile, TensorInfo}
import scallama.model.{Architecture, DensePlacement, DenseRequest}

/** Created by a backend only for a split. A failed construction has no live team,
  * and the backend's arena still owns every device allocation.
  */
private[cuda] final class DenseTarget(request: Option[DenseRequest], build: DenseRequest => DenseDevice):
  private var loaded = Option.empty[DenseDevice]
  def apply(file: GgufFile, kernels: Kernels): Option[DensePlacement] =
    // A Transformer can also be given a backend opened without a model.
    require(kernels.exact || kernels.wideExperts || !file.get[String]("general.architecture").contains(Architecture.Flint.id),
      "Flint needs 16-bit inputs on fast CUDA. Use Engine.load or open the backend with exact = true.")
    request.filter(_.file eq file).map { r =>
      scallama.VectorModule.demand(scallama.VectorModule.Place.ProcessorLayers, "this model")
      val device = loaded.getOrElse(build(r))
      loaded = Some(device)
      device.placement
    }
  def more(request: DenseRequest): Option[Int] =
    val count = loaded.fold(request.minimum)(_.placement.count)
    Option.when(request.forced.isEmpty && count < request.config.layers && request.obstacle.isEmpty)(count + 1)

  def weight(t: TensorInfo)(resident: Option[DevPtr] => DevWeight): DevWeight =
    loaded.fold(resident(None))(_.weight(t)(resident))
  def close(): Unit = loaded.foreach(_.close())
