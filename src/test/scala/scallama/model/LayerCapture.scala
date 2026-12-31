package scallama.model

import scala.util.Using
import scallama.backend.{Backend, CpuBackend, DeltaMemory, KvCacheType}
import scallama.gguf.GgufFile

/** A fixed sequence, one token per pass. A fused operation stays fused.
  * Read each buffer while its contents still belong to the current block.
  */
object LayerCapture:
  import LayerTrace.{Point, Record}

  def run(backend: Backend, file: GgufFile, tokens: Array[Int], residualsOnly: Boolean = false)(emit: Record => Unit): Unit =
    val model = Transformer(backend, file, maxBatch = 1, positions = tokens.length)
    val config = model.config
    require(config.causal && config.decision.isEmpty && config.pooling.isEmpty, "capture needs a causal text decoder")
    require(tokens.nonEmpty && tokens.length <= config.trainedContext, "give one or more tokens within the trained context")
    require(tokens.forall(t => t >= 0 && t < config.vocabSize), "a token is outside the vocabulary")
    require(backend.kvFormat != KvCacheType.Q8, "capture uses native KV storage")
    require(model.placement.isEmpty, "capture needs the whole model on one backend")
    model.calibrate(1, tokens.length)
    Pass(model, residualsOnly, emit).run(tokens)

  private final class Pass(val model: Transformer, residualsOnly: Boolean, emit: Record => Unit):
    import model.{backend, config}
    import model.layerPass.{stack, x}
    import stack.weights

    def run(tokens: Array[Int]): Unit =
      Using.resource(model.newSession(tokens.length)) { session =>
        backend.prefetchAtLoad(0L)
        tokens.foreach(step(session, _))
      }

    private def step(session: model.Session, token: Int): Unit =
      session.overflow(1).foreach(throw _)
      val part = model.Part(session, Array(Input.token(token)), 0, Sources.none)
      model.evaluated(Seq(part)) {
        val embedding = new Array[Float](config.dim)
        model.embedding(token, embedding, 0)
        backend.write(x, embedding, config.dim)
        emit(Record(Point(session.position, token, -1, -1, "input", "residual"), embedding))
        val batch = stack.Batch(part.runs.map(_.card), fixed = false)
        backend.repeating(1) {
          stack.begin(x, 1, _ => Some(token), config.ngrams.fold(Array.emptyIntArray) { shape =>
            shape.rowsOfPass(1, Seq(NgramShape.Read(0, part.inputs, session.history.earlier)))
          })
          for visit <- 0 until config.layers do layer(batch, session.position, token, visit)
        }
        emit(Record(Point(session.position, token, -1, -1, "output", "logits"), model.logitsOf(session, 0).clone()))
      }

    private def processorState(memory: Option[backend.Memory]): DeltaMemory = memory match
      case Some(state: DeltaMemory) => state
      case _ => throw IllegalArgumentException("expected processor recurrent state")

    private def layer(batch: stack.Batch, position: Int, token: Int, visit: Int): Unit =
      val run = batch.runs.head
      val physical = config.looping.fold(visit)(_.layerOf(visit))
      val mixer = if config.recurrent(visit) && config.looping.isEmpty then "recurrent" else "attention"
      lazy val feed = config.nemo match
        case Some(nano) => if nano.dense(visit) > 0 then "ffn" else "experts"
        case None if config.looping.isDefined => "experts"
        case None => weights.blocks(visit).ffn match
          case _: weights.Dense => "ffn"
          case _ => "experts"

      def record(block: String, state: String, values: Array[Float], stream: Int = 0): Unit =
        if values.nonEmpty then emit(Record(Point(position, token, physical, visit, block, state, stream), values))

      def residual(block: String): Unit =
        val count = if config.nemo.isDefined then 3 else config.streams.fold(1)(_.count)
        val buffer = if count > 1 then stack.residuals else x
        for i <- 0 until count do
          val row = new Array[Float](config.dim)
          backend.read(buffer, i * config.dim, row)
          record(block, "residual", row, i)

      def cacheRows(): Unit = run.cache match
        case cache: CpuBackend.Kv =>
          val kept = cache.layout.layers(visit)
          if kept.width > 0 then
            val offset = kept.slot(position) * kept.width
            record(mixer, "key", cache.k(visit).slice(offset, offset + kept.width))
            record(mixer, "value", cache.v(visit).slice(offset, offset + kept.width))
        case _ => throw IllegalArgumentException("use residuals only on a card")

      def indexKeys(attention: weights.Attention): Unit =
        for shape <- config.indexer; own <- attention.indexer if run.index.isDefined do
          // The state drops a row's raw key as soon as its block closes. Read it where the layer projected it.
          val key = new Array[Float](shape.headDim)
          backend.read(stack.indexing.get.keys, 0, key)
          record("index", "key", key)
          if (position + 1) % shape.block == 0 then
            val offset = position / shape.block * shape.headDim
            record("index", "pooled", processorState(run.index).inputs(own.slot).slice(offset, offset + shape.headDim))

      def memory(slot: Int, pending: Int = 0): Unit =
        val live = processorState(run.memory)
        // The raw keys of the indexer's open blocks follow the n-gram rows.
        if config.ngrams.exists(_.layer == visit) then record(mixer, "history", live.history.take(config.memory.get.history))
        record(mixer, "window", live.inputs(slot).dropRight(pending))
        record(mixer, "matrix", live.maps(slot).clone())

      def mixed(): Unit =
        if !residualsOnly then
          config.looping match
            case Some(loop) =>
              cacheRows()
              memory(visit, (loop.nConv - 1) * config.dim)
            case None if weights.nano.isDefined =>
              val nano = weights.nano.get
              nano.layers(visit).mixer match
                case r: nano.Recurrent => memory(r.slot)
                case a: nano.Attention =>
                  for index <- run.index do
                    val width = nano.index.headDim
                    val start = position * width
                    record("index", "key", processorState(Some(index)).inputs(a.slot).slice(start, start + width))
                  cacheRows()
            case None => weights.blocks(visit).mixer match
              case a: weights.Attention =>
                indexKeys(a)
                cacheRows()
              case m: weights.Linear => memory(m.slot)
              case c: weights.ShortConv => memory(c.slot)
              case _: weights.Borrowing => ()
        residual(mixer)

      def fed(): Unit =
        // Only the last group of convolution channels advances in the experts block.
        if !residualsOnly then for loop <- config.looping do
          val window = processorState(run.memory).inputs(visit)
          record(feed, "window", window.takeRight((loop.nConv - 1) * config.dim))
        residual(feed)

      stack.looped match
        case Some(loop) => loop.observe(visit, x, run.cache, run.memory.get, run.span)(mixed(), fed())
        case None if config.lightning.isDefined =>
          stack.observe(visit, x, batch) {
            config.lightning.get.blocks(visit) match
              case LightningBlock.Mamba(slot) =>
                if !residualsOnly then memory(slot)
                residual("recurrent")
              case LightningBlock.Attention =>
                if !residualsOnly then cacheRows()
                residual("attention")
              case LightningBlock.Experts => residual("experts")
          }
        case None =>
          stack.observe(visit, x, batch)(mixed())
          if weights.nano.forall(_.layers(visit).feed.isDefined) then fed()
