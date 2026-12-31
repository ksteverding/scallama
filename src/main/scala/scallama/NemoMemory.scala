package scallama

import java.util.Locale
import scallama.backend.{Backend, HostMemory}
import scallama.gguf.GgufFile
import scallama.model.{Architecture, LightningConfig, ModelConfig, SessionCache, Transformer}

private[scallama] object NemoMemory:
  /** Each slot can keep a copy of its recurrent state at every mark. Count the address
    * CUDA gives the empty matrix plane of every live index too.
    *
    * One slot grows at a time. LayerMemory releases the old index before CacheStorage
    * enlarges the KV cache. The host may have no room to hold a copy of the cache then, so
    * allow for the larger of the two copies. Engine.cacheBudget already counts the live KV.
    */
  def reserve(backend: Backend, config: ModelConfig, context: Int, slots: Int): Long =
    if config.nemo.isEmpty && config.lightning.isEmpty then 0L
    else
      val marks = config.memory.get.devicePlanes(config.recurrent.count(identity))
      val index = config.indexMemory(context).toSeq.flatMap(_.devicePlanes(config.recurrent.count(!_)))
      val held = backend.recurrentBytes(marks, slots * Transformer.MaxMarks) + backend.recurrentBytes(index.take(1), slots)
      if !backend.growsKv || context <= SessionCache.Small then held
      else
        val oldIndex = backend.recurrentBytes(index, 1)
        val oldKv = if backend.cudaOrdinal.isDefined || backend.deviceMemory.isDefined then
          val bytes = backend.kvCacheBytes(context, config.kvWidths.toIndexedSeq)
          2 * backend.allocationBytes(bytes / 2)
        else 0L
        held + oldIndex.max(oldKv)

  /** A mapping can be larger than RAM. Warn before a partial placement starts reading experts
    * from it, while the host can still make room for the file cache.
    */
  def checked(file: GgufFile): GgufFile =
    val weights = active(file)
    message(weights, HostMemory.besidesCache.orElse(HostMemory.total)).foreach(Console.err.println)
    weights

  private def active(file: GgufFile): GgufFile =
    if !LightningConfig.hasPrediction(file) then file
    else
      val prefix = s"blk.${file[Int]("nemotron_h_moe.block_count") - 1}."
      file.presented(file.metadata, file.tensors.filterNot((name, _) => name.startsWith(prefix)))

  def warning(file: GgufFile, available: Option[Long]): Option[String] =
    message(active(file), available)

  private def message(file: GgufFile, available: Option[Long]): Option[String] =
    available.filter(_ < file.byteSize).map { bytes =>
      val experts = file.tensors.valuesIterator.filter(t => t.name.endsWith(".ffn_up_exps.weight") || t.name.endsWith(".ffn_down_exps.weight"))
        .map(_.data.byteSize()).sum
      def gib(n: Long) = "%.1f GiB".formatLocal(Locale.ROOT, n.toDouble / (1L << 30))
      val model = if file.get[String]("general.architecture").contains(Architecture.NemotronHMoe.id) then "Nemotron Lightning" else "NemoChonk"
      s"$model maps ${StartReport.bytes(file.byteSize)}, including ${gib(experts)} of routed experts. " +
        s"Host RAM has ${gib(bytes)} available. Reading experts from disk can slow generation. Free host RAM or use a smaller model."
    }
