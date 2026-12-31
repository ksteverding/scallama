package scallama.model

import scallama.Top
import scala.annotation.tailrec
import scala.collection.mutable
import scala.util.Using

/** Greedy decode with a known continuation. Only the proposer sees that continuation.
  * A round emits the matching prefix and one token chosen by the target.
  */
private[scallama] object DFlashReplay:
  final case class Result(answer: Vector[Vector[Int]], accepted: Int, drafted: Int, rounds: Int, drafts: Int, passes: Int, nanos: Long)

  def plain(model: Transformer, prompts: Vector[Array[Int]], tokens: Int): Result =
    DFlashReplay(model).run(prompts, tokens, None)

  def synthetic(model: Transformer, prompts: Vector[Array[Int]], answer: Vector[Vector[Int]], proposals: Int, mean: Double): Result =
    require(answer.nonEmpty && answer.size == prompts.size && answer.forall(_.size == answer.head.size))
    require(proposals >= 1 && proposals <= 8 && mean >= 0 && mean <= proposals)
    require(model.config.vocabSize >= 2)
    val replay = DFlashReplay(model)
    replay.run(prompts, answer.head.size, Some(replay.Oracle(answer, proposals, mean)))

  private def best(scores: Top | Array[Float]): Int = scores match
    case row: Top =>
      require(row.complete && row.values.head.isFinite, "no finite winner")
      row.indices.head
    case all: Array[Float] => best(Top.of(all, 1))

private[scallama] final class DFlashReplay(val model: Transformer):
  import DFlashReplay.*
  private val recurrent = model.config.memory.nonEmpty
  // The processor has no keepingAfter. Mark before the check and replay after a miss.
  private val replayOnHost = recurrent && !model.backend.keepsAfter

  /** The session has read everything except the last token and possibly a few accepted
    * tokens since its last recurrent checkpoint. Those go into the next pass too.
    */
  private final class Lane(val index: Int, val session: model.Session, val prompt: Array[Int], first: Int):
    val output = mutable.ArrayBuffer(first)
    def known: Int = prompt.length + output.size - 1 - session.position
    def pending: Array[Int] = output.takeRight(1 + known).toArray
    // Counts belong to this request and advance only after verification.
    var accepted = 0
    var drafted = 0
    var drafts = 0
    var lastRead = 1

  private trait Draft:
    def prefill(session: model.Session, prompt: Array[Int]): Unit = ()
    def propose(lane: Lane, limit: Int, round: Int): Vector[Int]
    def pair: Boolean = false

  /** The real prediction block, at its fixed maximum length for an isolated request.
    * Load before placing the experts. The block in Qwen4 has experts of its own.
    */
  final class Prediction(context: Int) extends AutoCloseable:
    private val dense = Option.when(PredictionLayer.present(model.gguf))(PredictionLayer[model.type](model, context))
    private val streams = Option.when(NextToken.present(model.gguf))(model.predictor(context))
    val available: Boolean = dense.isDefined || streams.isDefined
    def close(): Unit = streams.foreach(_.close())

    private val source = new Draft:
      override def pair: Boolean = streams.isDefined
      override def prefill(session: model.Session, prompt: Array[Int]): Unit =
        streams.foreach(_.advance(prompt.tail, 0, ask = false))
        dense.foreach { layer =>
          layer.follow(session, session.position, Some(prompt.last))
          // Flush the layer's waiting rows before timing. Its prediction here is unused.
          val seed = layer.Start(session, session.position - 1, prompt.last)
          layer.draftBatch(Seq(seed), 1, Some(1))((_, _) => None)
        }

      def propose(lane: Lane, limit: Int, round: Int): Vector[Int] =
        val session = lane.session
        dense match
          case Some(layer) =>
            layer.follow(session, lane.lastRead, Some(lane.output.last))
            val guesses = Vector.newBuilder[Int]
            val seed = layer.Start(session, lane.lastRead - 1, lane.output.last)
            layer.draftBatch(Seq(seed), limit.min(layer.most), Some(1)) { (_, row) =>
              val token = best(row)
              guesses += token
              Some(token)
            }
            guesses.result()
          case None =>
            val shifted = lane.output.takeRight(lane.lastRead).toArray
            streams.get.advance(shifted, session.position - shifted.length, session.canCheckPair).toVector

    def apply(prompt: Array[Int], tokens: Int): Result =
      require(available)
      run(Vector(prompt), tokens, Some(source))

  /** The difference between successive cumulative counts alternates floor and ceiling
    * without random drift. Stagger requests so that their rejections need not coincide.
    */
  private final class Oracle(answer: Vector[Vector[Int]], width: Int, mean: Double) extends Draft:
    def propose(lane: Lane, limit: Int, round: Int): Vector[Int] =
      def count(n: Int) = math.floor(n * mean + lane.index.toDouble / answer.size).toInt
      val keep = count(round + 1) - count(round)
      val start = lane.output.size
      Vector.tabulate(width.min(limit)) { i =>
        val id = answer(lane.index)(start + i)
        if i < keep then id else (id + 1) % model.config.vocabSize
      }

  private final case class Check(lane: Lane, guesses: Vector[Int]):
    val known = lane.known
    private val boundary = model.config.indexer.map(_.exactUntil - lane.session.position).filter(_ > 0)
    private val cap = if recurrent then model.maxPass.min(CheckStates.Rows) else model.maxPass
    private val room = boundary.fold(cap)(cap.min) - known - 1
    require(known >= 0 && room >= 0)
    private val (here, later) = guesses.splitAt(room)
    val inputs = lane.pending ++ here
    val asked = inputs.length
    require(lane.session.history.takesBack(inputs.length, keepNew = known + 1), "window too short to rewind a draft")

    def finish(rows: IndexedSeq[Top | Array[Float]]): Int =
      require(rows.size == asked)
      val hits = here.indices.takeWhile(i => here(i) == best(rows(known + i))).length
      val next = best(rows(known + hits))
      val session = lane.session
      val end = session.position - here.size + hits
      val left = session.truncate(end)
      lane.output ++= here.take(hits)
      lane.output += next
      lane.accepted += hits
      lane.lastRead = hits + 1
      // The last logit row also judges the next proposal outside this pass.
      // Only a match needs another pass for the rest of the draft and the bonus.
      if hits == here.size && later.headOption.contains(next) then
        lane.accepted += 1
        verify(Vector(Check(lane, later.tail)), pair = false)
      else if replayOnHost && left < end then
        require(left == end - known - hits - 1)
        session.evalEachTop(inputs.take(end - left), 1)
        1
      else
        require(left >= end - hits, "lost the pending token")
        0

  /** The model lends one set of recurrent checkpoints. Decide a check and return them
    * before another session writes them. Ordinary attention can share a pass.
    */
  private def verify(checks: Vector[Check], pair: Boolean): Int =
    val width = if recurrent then 1 else Transformer.MaxLogitRows.min(model.maxPass) / checks.map(_.asked).max
    checks.grouped(width).map { batch =>
      val first = batch.head
      val session = first.lane.session
      val replay =
        if replayOnHost then
          session.mark()
          first.finish(session.evalEachTop(first.inputs, 1))
        else if pair && first.guesses.nonEmpty then session.checkPair(first.inputs)(first.finish)
        else
          val parts = batch.map(c => c.lane.session -> Input.tokens(c.inputs))
          val outputs = LogitRows(batch.map(_.asked), first.known)
          val rows = model.evalRows(parts, _ => Sources.none, outputs, Some(1), () => (),
            retryable = false, decode = false, scheduled = false)
          batch.indices.map(i => batch(i).finish(rows(i))).sum
      1 + replay
    }.sum

  private def step(lanes: Vector[Lane]): Unit =
    val parts = lanes.map(lane => lane.session -> Input.tokens(lane.pending))
    val rows = model.evalTogetherTop(parts, Sources.none, 1)
    for i <- lanes.indices do lanes(i).output += best(rows(i))

  /** By how much the winner leads the runner-up after `prompt` and the tokens in `prefix`. */
  def lead(prompt: Array[Int], prefix: Vector[Int]): Float =
    val read = prompt ++ prefix
    Using.resource(model.newSession(read.length + 1)) { session =>
      if read.length > 1 then session.eval(Input.tokens(read.init)): Unit
      val row = model.evalTogetherTop(Seq(session -> Array(Input.token(read.last))), Sources.none, 2).head
      row.values(0) - row.values(1)
    }

  private def run(prompts: Vector[Array[Int]], tokens: Int, draft: Option[Draft]): Result = Using.Manager { use =>
    require(prompts.nonEmpty && prompts.forall(_.nonEmpty) && tokens >= 2)
    val lanes = prompts.zipWithIndex.map { (prompt, i) =>
      val session = use(model.newSession(prompt.length + tokens))
      if prompt.length > 1 then
        session.eval(Input.tokens(prompt.init))
        draft.foreach(_.prefill(session, prompt))
      val first = model.evalTogetherTop(Seq(session -> Array(Input.token(prompt.last))), Sources.none, 1).head
      Lane(i, session, prompt, best(first))
    }
    val start = System.nanoTime()
    @tailrec def decode(rounds: Int, passes: Int): Result =
      val active = lanes.filter(_.output.size < tokens)
      if active.isEmpty then
        val elapsed = System.nanoTime() - start
        Result(lanes.map(_.output.toVector), lanes.map(_.accepted).sum, lanes.map(_.drafted).sum,
          rounds, lanes.map(_.drafts).sum, passes, elapsed)
      else draft match
        case None =>
          step(active)
          decode(rounds, passes + 1)
        case Some(source) =>
          val checks = active.map { lane =>
            val limit = tokens - lane.output.size - 1
            val guesses = if limit > 0 then source.propose(lane, limit, rounds) else Vector.empty
            lane.drafted += guesses.length
            if guesses.nonEmpty then lane.drafts += 1
            Check(lane, guesses)
          }
          val drafted = checks.exists(_.guesses.nonEmpty)
          val count = verify(checks, source.pair)
          decode(if drafted then rounds + 1 else rounds, passes + count)
    decode(0, 0)
  }.get
