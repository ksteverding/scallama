package scallama.cuda

import scallama.model.ModelConfig

/** Kernels that a model loads when a pass first needs them: those of layers that remember, of
  * several residual streams and of chosen blocks. A placement whose device memory is planned
  * (a model split between card and host, experts partly on the host) may ask the device for
  * nothing once it serves, so it loads them ahead; any other placement loads each on first use.
  */
private[cuda] object FirstUse:
  /** Whether the placement is planned, having loaded for it what `model` would load later.
    * The kernels come first: the experts' workspace then measures the memory that is left.
    */
  def planned(splitting: Boolean, experts: ExpertCache, model: Option[ModelConfig], kernels: Kernels, streams: Option[CudaStreams]): Boolean =
    if splitting || experts.partial then
      for config <- model do
        if config.recurrent.contains(true) then
          val _ = kernels.recurrent
        streams.foreach(_.prepare(config))
    splitting || experts.prepareServing()
