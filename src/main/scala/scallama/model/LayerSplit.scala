package scallama.model

import scallama.backend.{Backend, CpuBackend, KvPages}
import scallama.gguf.GgufFile

/** A dense decoder with one resident range per device. The caller owns both backends
  * and the mapped file. One thread runs the ranges in order. The first range works in
  * the host array that LayerPass already copies to the second backend once per pass.
  */
private[scallama] object LayerSplit:
  def apply(file: GgufFile, first: CpuBackend, last: Backend, cut: Int, batch: Int, context: Int): Transformer =
    val config = ModelConfig.fromGguf(file)
    require(first ne last, "each range needs its own backend")
    require(!first.splitting && !last.splitting, "a backend already splitting layers cannot take a range")
    require(first.kvFormat == last.kvFormat, "the two ranges need the same KV format")
    require(last.capsScoresAt(config.attentionSoftCap), "the last backend has a different attention cap")
    require(cut > 0 && cut < config.layers, "each device needs at least one layer")
    check(file, config, batch, context)
    val placement = DensePlacement(cut, first, None, s"layers 0 to ${cut - 1} and $cut to ${config.layers - 1}",
      context, batch, residentPair = true)
    new Transformer(last, file, batch, None, Some(placement), context)

  private[model] def check(file: GgufFile, config: ModelConfig, batch: Int, context: Int): Unit =
    require(batch > 0 && context > 0 && context <= config.trainedContext, "invalid batch or context for the two ranges")
    DenseRequest(file, config, batch, context, slots = 1).obstacle.foreach(reason => throw IllegalArgumentException(reason))
    // A single residual per row must suffice. Each layer reads only its own sequence cache.
    require(config.allowsSharedKv && config.streams.isEmpty && config.indexer.isEmpty && config.ngrams.isEmpty &&
      config.deepstack == 0 && config.ropeAxes.isEmpty && config.pooling.isEmpty && config.projected.isEmpty &&
      !file.tensors.contains("cls.output.weight"), "two resident ranges need a dense text decoder with full causal attention")

  private[model] def checkBatch(parts: Seq[(Transformer#Session, Array[Input])]): Unit =
    for (session, inputs) <- parts do
      if session.slides then session.capacity.checkCut(inputs.length)
      else session.overflow(inputs.length).foreach(throw _)

  /** A direct rewrite can detach the last shared page before another range
    * refuses the pass. Keep both old mappings until the whole batch succeeds.
    * Scheduled passes have already reserved their rows before they get here.
    */
  private[model] def preserveShared[A](parts: Seq[Transformer#Part])(run: => A): A =
    def next(rest: Iterator[Transformer#Part]): A =
      if !rest.hasNext then run
      else
        val part = rest.next()
        if part.reserved || !part.session.paged then next(rest)
        else preservingTail(part.session)(next(rest))
    next(parts.iterator)

  /** A verification can span several passes and rewind all of them on failure. */
  private[model] def preservingTail[A](session: Transformer#Session)(run: => A): A =
    val from = session.position
    if from % KvPages.BlockSize == 0 then run
    else session.host.get.cache.paging.get.table.preservingTail(from) {
      session.cache match
        case cpu: CpuBackend.Kv => cpu.paging.get.table.preservingTail(from)(run)
        case _ => run
    }
