package scallama.model

import scallama.Sizes
import scallama.{loop, Top}
import scallama.backend.{Backend, KvLayout, Span}
import scallama.gguf.GgufFile
import scala.annotation.tailrec
import java.util.concurrent.atomic.AtomicReference

/** The prediction layer in the file of a dense Qwen3.5 or of Lightning. It drafts for one sequence at a time.
  *
  * It reads the target's final state of every row together with the token after it (`PredictionBlock`).
  * So it is always some rows behind the target. `follow` keeps the states of the rows that a pass
  * read. The layer reads them when a proposal is wanted, or before that when as many rows wait as
  * one pass of the layer takes. The first proposal follows the last of these rows. For the second
  * proposal, the layer reads one more row, from its own state and its first proposal. The next
  * true row takes that row's place.
  *
  * Its cache is a ring of the last rows of one sequence. Some rows do not go on from the last rows
  * it read. That happens because a pass read several sequences, or because another sequence had
  * its turn. These rows start a new history. The layer then proposes from what it has read since,
  * and it is right a little less often until it has read more.
  *
  * The sequences and their passes come first for the memory of the device. Where they find no
  * memory and nothing else can give any, the layer gives back all it has there (`giveBack`). The
  * target then continues without it.
  *
  * @param context the number of positions in the longest sequence
  * @param window  how far back the layer reads
  */
private[scallama] final class PredictionLayer[M <: Transformer & Singleton](val model: M, context: Int, window: Int = PredictionLayer.Window) extends Proposer[M]:
  import PredictionLayer.*
  import model.backend
  import model.config.{dim, normEps, vocabSize}

  private val shape = attention(model.gguf, model.config).getOrElse(throw IllegalArgumentException(Unread)).copy(window = window)
  private val ring  = layout(context, shape)

  /** What the layer has on the device. */
  private final class Loaded:
    val block = PredictionBlock[backend.type](model.stack, model.gguf, model.config, shape, Rows, context)
    val cache = backend.kvCache(ring)
    /** The states of the rows that wait to be read. */
    val waiting = backend.alloc(Sizes.elements(Rows, dim))

  // The decoder worker owns the layer. Other threads ask only `most`, which reads this field.
  private val loaded = AtomicReference(Option(backend.releasable(Loaded())))
  // The memory for the states that a check goes back to is allocated here.
  // So serving does not have to find memory for them.
  model.layerPass.checks.prepare(): Unit
  // An allocation inside `compute` can call `giveBack` on the same thread. Keep the memory until the call ends.
  private var computing = false
  // The token after each row that waits.
  private val tokens = new Array[Int](Rows)

  /** Runs `work` with the layer's device memory, if the layer still has it. */
  private def compute(work: Loaded => Unit): Unit = loaded.get.foreach { held =>
    computing = true
    try work(held.value)
    finally computing = false
  }

  override def giveBack(): Boolean = !computing && {
    val own = loaded.getAndSet(None)
    history = None
    if own.nonEmpty then Console.err.println("no memory for a sequence or its pass: gave back the model's prediction layer, continuing without drafting")
    own.foreach(_.release())
    // A check that is under way keeps its states. They are given back when memory is short again.
    model.layerPass.checks.giveBack() || own.nonEmpty
  }

  /** @param from    the position in `session` of the first row of the history
    * @param read    rows of the history that are in the cache; `held` rows wait behind them
    * @param written rows the ring was written to, proposals included. The count tells what a step back can still find
    */
  private final case class History(session: model.Session, from: Int, read: Int = 0, held: Int = 0, written: Int = 0):
    def end: Int = from + read + held
    /** The history up to position `at`, if the ring still has the rows before it. The last of these
      * rows was read together with the token that followed it then. After a step back another token
      * can follow. The row stays as it is: a new history would cost all the others, and whatever the
      * layer proposes is checked.
      */
    def upTo(at: Int): Option[History] =
      if at >= from + read then Option.when(at <= end)(copy(held = at - from - read))
      else Option.when(at >= from && ring.rewindFloor(written) <= at - from)(copy(read = at - from, held = 0))

  // One ring serves one session at a time. Its history changes as rows arrive and as the layer reads them.
  private var history = Option.empty[History]

  // The kernels keep the state after each row of one sequence.
  override def alone: Boolean = true
  /** Lightning's layer rests while conversations have the place of experts: its own would keep more of the target's away. */
  private def rests: Boolean = model.config.experts.nonEmpty && backend.expertsBorrow && !backend.expertsLentWhole
  override def most: Int = if loaded.get.isEmpty || rests then 0 else Most
  override def present: Boolean = loaded.get.nonEmpty

  override def rehearse(context: Int): Unit = model.placement match
    case None => super.rehearse(context)
    case Some(split) =>
      try split.confirmRounds(this, context)
      finally history = None

  override def follows(session: model.Session): Boolean =
    history.exists(h => (h.session eq session) && h.held > 0 && h.end == session.position && session.history.stayed == h.end)

  override def follow(session: model.Session, kept: Int, next: Option[Int], first: Int): Unit = for last <- next do compute { on =>
    val at    = session.position - kept
    val start = history.filter(h => (h.session eq session) && session.history.stayed >= at).flatMap(_.upTo(at)).getOrElse(History(session, at))
    def token(position: Int) = if position == session.position then last else session.history(position).fold(identity)((_, _) => throw IllegalStateException("a prediction reads only tokens"))

    @tailrec def append(done: Int, before: History): History =
      if done >= kept then before
      else
        val now = if before.held == Rows then readWaiting(on, before) else before
        val n   = (kept - done).min(Rows - now.held)
        backend.copy(model.layerPass.x, done * dim, on.waiting, now.held * dim, n * dim)
        loop(n)(i => tokens(now.held + i) = token(at + done + i + 1))
        append(done + n, now.copy(held = now.held + n))
    history = Some(append(0, start))
    session.history.noted()
  }

  /** Reads the rows that wait: the target's last layer left their states, and its last normalization comes first. */
  private def readWaiting(on: Loaded, h: History): History =
    import on.{block, cache, waiting}
    model.stack.weights.outNorm.foreach(backend.rmsNorm(waiting, _, h.held, dim, normEps, waiting))
    block(block.layer.Run(cache, None, Span(0, h.held, h.read), None), waiting, 0)(tokens(_))
    h.copy(read = h.read + h.held, held = 0, written = h.written.max(h.read + h.held))

  def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit = compute { on =>
    import on.{block, cache, waiting}
    for h <- history if starts.nonEmpty do
      require(starts.sizeIs == 1 && length <= Most && follows(starts.head.session), "the layer drafts for the sequence it follows")
      backend.claimTop(vocabSize, k.fold(1)(_.min(vocabSize)))
      val last = h.held - 1
      val now  = readWaiting(on, h)
      history = Some(now)
      def step(row: Int, ahead: Int): Unit =
        propose(0, block.scores(row, k)).filter(_ => ahead < length).foreach { token =>
          // The layer's own state is used instead of the target's, which has not read this token.
          backend.copy(block.states, row * dim, waiting, 0, dim)
          block(block.layer.Run(cache, None, Span(0, 1, now.read + ahead - 1), None), waiting, 0)(_ => token)
          history = Some(now.copy(written = now.written.max(now.read + ahead)))
          step(0, ahead + 1)
        }
      step(last, 1)
  }

private[scallama] object PredictionLayer:
  /** The most tokens drafted before a check: a state is kept after each row that may be the last to stay (`CheckStates`). */
  val Most = CheckStates.Places

  /** Rows the layer reads together. */
  val Rows = 256

  /** How far back the layer sees on its own: its cache is a ring that holds this many rows plus
    * the rows of one pass, whatever the context.
    */
  val Window = 8192

  private val family = Architecture.Qwen35.id

  def present(file: GgufFile): Boolean = LightningConfig.hasPrediction(file) || ofQwen(file)

  private def ofQwen(file: GgufFile): Boolean =
    file.get[String]("general.architecture").contains(family) && file.get[Int](s"$family.nextn_predict_layers").contains(1)

  /** How the layer attends, over its window. Lightning's file says it. In a dense Qwen the layer
    * attends as the target's layers of full attention do. The engine reads the layer of a Qwen only
    * in a model that has linear attention as well, no experts, no convolutions, and a layer of full
    * attention in the target. Otherwise the result is None.
    */
  private[scallama] def attention(file: GgufFile, config: ModelConfig): Option[AttentionShape] =
    def ofTarget =
      val dense = ofQwen(file) && config.delta.isDefined && config.conv.isEmpty && config.experts.isEmpty
      if dense then config.attention.reverseIterator.find(_.kvHeads > 0) else None
    config.lightning.fold(ofTarget)(_.prediction).map(_.copy(window = Window))

  private[scallama] def layout(context: Int, shape: AttentionShape): KvLayout =
    KvLayout.windowed(context, IndexedSeq(shape.kvHeads * shape.headDim), IndexedSeq(shape.window))(_ => Rows)

  val Unread = "the engine does not read a prediction layer of this kind"

  /** The number of bytes the layer takes on a device next to its target: its weights and cache,
    * the states a check keeps, and the memory it computes in. None where the engine does not read
    * the layer.
    */
  def bytes(backend: Backend, file: GgufFile, config: ModelConfig, context: Int): Option[Long] = attention(file, config).map { shape =>
    val weights = file.tensors.valuesIterator.filter(_.name.startsWith(s"blk.${config.layers}.")).map(DeviceNeeds.expertsOnDevice(file)).sum
    val (queries, keys) = (config.heads * shape.headDim, shape.kvHeads * shape.headDim)
    val floats  = Rows * (6L * config.dim + 5L * queries + 2L * keys + 2L * config.ffnDim) + config.vocabSize
    weights + backend.kvCacheBytes(layout(context, shape)) + backend.recurrentBytes(config.statePlanes(context), CheckStates.Places) + 4 * floats
  }
