package scallama

import scallama.backend.KvCacheType
import scallama.gguf.GgufFile
import scallama.model.{Architecture, ModelConfig}
import scallama.vision.PixtralVision

/** What NemoChonk, Nemotron Lightning and Mistral 3 can be loaded with, asked before a backend opens. */
private[scallama] object NemoFiles:
  def check(gguf: GgufFile, config: ModelConfig, media: Option[GgufFile], options: EngineOptions): Unit =
    val beside = media.filterNot(_ eq gguf)
    if config.lightning.isDefined then
      require(beside.isEmpty, "Nemotron Lightning requires the text file alone, without a projector")
    if config.nemo.isDefined then
      require(options.device == Device.Cpu || options.kvCacheType != KvCacheType.Q8,
        "NemoChonk on CUDA needs native KV. Leave --kv-cache q8 out or use --backend cpu.")
    for file <- beside if config.architecture.pixtral do
      require(file.get[String]("clip.projector_type").contains(PixtralVision.Kind) && !file.metadata.contains("clip.vision.projector_type"),
        s"${config.architecture.id} needs an image encoder with clip.projector_type=pixtral")
    if config.nemo.isDefined || config.lightning.isDefined then NemoMemory.warn(gguf)

  def checkDraft(config: ModelConfig, draft: Option[GgufFile]): Unit =
    require(config.nemo.isEmpty || !draft.exists(_.get[String]("general.architecture").contains(Architecture.NemoChonk.id)),
      "NemoChonk cannot draft with an MTP prediction layer. Leave the draft file out.")
    require(config.lightning.isEmpty || draft.isEmpty, "Nemotron Lightning does not support a separate draft or prediction head")
