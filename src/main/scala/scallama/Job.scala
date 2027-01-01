package scallama

import scallama.model.{ContextOverflow, GeneratedLens, Input, Rows, SourceId, SpeculativeGenerator}
import scallama.sampling.{ConstrainedSampler, Sampler}
import scallama.tokenizer.{SampledText, SpecialToken, Tokenizer, Utf8Assembler}
import java.util.concurrent.CompletableFuture
import scala.collection.mutable
import scala.util.Try
import scala.util.control.NonFatal

/** The caller makes the job and can cancel its future. While the job waits, the caller,
  * the alarm or the worker can take its queue lease and release the output claim.
  * Once the worker activates the lease, only that thread advances the job. It owns the
  * sampler, prompt position and marks, output buffers, counters and times.
  *
  * @param rests positions in the prompt where a pass has to end, so that the session is
  *              marked there (see [[Job.resting]])
  * @param aloud whether the answer is spoken, and how (see [[Talk]])
  * @param silent the tokens that are not text of an answer: the markers around pictures
  *               and sound in a prompt
  */
private final class Job(
    val request: CompletionRequest, val prompt: Encoded, onText: SampledText => Unit, metrics: Metrics, tokenizer: Tokenizer, rests: Seq[Int] = Nil,
    val aloud: Option[SpeechSink] = None, val constrained: Option[ConstrainedSampler] = None,
    onTokens: Seq[TokenLogProb] => Unit = _ => (), silent: Set[Int] = Set.empty, val reading: Option[GeneratedLens] = None,
):
  private val scope = WorkScope.current
  private val memory = ResponseMemory.current
  private val output = OutputHandover.current
  output.foreach(_.prompt(prompt.inputs.length))
  /** Whether the caller's answer is a stream whose status has not been sent yet. */
  def opens: Boolean = output.exists(!_.opened)
  /** The request was not refused for its length or for lack of memory: its stream may begin. */
  def opened(): Unit = output.foreach(_.open())
  /** The scheduler moved this request on (`WorkScope.progressed`). */
  def progressed(): Unit = scope.foreach(_.progressed())
  private val claims = OutputClaim()
  def holdOutput(): Unit = claims.hold()
  /** An ending gives the claim back before its result can be seen. The caller may send the
    * next request at once, and that request needs the room. After a cancellation or a
    * timeout the worker may still be computing, so the claim stays until the slot is
    * retired.
    */
  def releaseOutput(): Unit = claims.release()

  private val textBytesPerUnit = request.prompt match
    case _: Prompt.Raw => if output.isDefined then 16L else 64L
    case _ => 256L // tool calls can expand into boxed JSON values
  // Only the worker reads and sets this. It holds a scoped answer until it gives the session
  // back. An HTTP retry can arrive as soon as the caller sees success. An unscoped caller gets
  // the answer at finish.
  private var terminal = Option.empty[CompletionResult]
  val result  = new CompletableFuture[Either[Rejection, CompletionResult]]
  val sampler = Sampler(request.sampling)
  /** What was drafted for the answer and what the model kept of it, when the answer is
    * written with speculative decoding.
    */
  val drafts  = SpeculativeGenerator.Stats()

  private val entries         = mutable.ArrayBuffer.empty[TokenLogProb]
  private val owedTokens      = mutable.ArrayBuffer.empty[TokenLogProb]
  private val generatedTokens = mutable.ArrayBuffer.empty[Int]

  /** Speech, a streamed lens, constraints and log probabilities need the dense target scores. */
  def few: Option[Int] = if reading.nonEmpty || aloud.nonEmpty || constrained.exists(_.active) || request.logProbs.nonEmpty then None else sampler.few

  private def noteLogProbs(logits: Array[Float] | Top, token: Int): Unit =
    request.logProbs match
      case Some(k) => logits match
        case all: Array[Float] =>
          val (logProb, top) = Sampler.tokenLogProb(all, token, k)
          val entry = TokenLogProb.of(tokenizer, token, logProb, top)
          memory match
            case Some(claim) =>
              claim.charge(entry.top.foldLeft(ResponseMemory.tokenBytes(entry.text, entry.bytes))((n, a) => n + ResponseMemory.tokenBytes(a.text, a.bytes)))
            case None => ()
          entries += entry
          owedTokens += entry
        case _ => ()
      case None => ()

  def logProbs: Seq[TokenLogProb] = entries.toSeq
  /** The tokens of the answer, where the request asks for a lens over them. Read them once `result` is there. */
  def answer: Seq[Int] = generatedTokens.toSeq

  /** Inputs the model has to evaluate before the next token can be sampled. */
  private var cursor = Job.Pending(Array.empty[Input], 0)
  def pendingCount: Int = cursor.length
  def pending: Array[Input] = cursor.remaining
  /** The first of `pending`, without a copy of the others. */
  def nextPending: Option[Input] = cursor.next
  def pending_=(inputs: Array[Input]): Unit = cursor = Job.Pending(inputs, 0)
  def resumePrompt(from: Int): Unit = cursor = Job.Pending(prompt.inputs, from)
  def passLength(limit: Int): Int = cursor.passLength(limit)
  /** Up to `most` of the inputs that are left. */
  def coming(most: Int): Array[Input] =
    val left = cursor
    left.inputs.slice(left.from, left.from + most)

  def takePending(n: Int): Array[Input] =
    val current = cursor
    val end = current.from + Math.clamp(n, 0, current.length)
    val now = current.inputs.slice(current.from, end)
    cursor = current.copy(from = end)
    now

  /** The rows of the prompt's images and sounds; filled in on admission. */
  var sourceRows: Map[SourceId, Rows] = Map.empty
  // Prompt tokens taken from the cache; written when the slot is chosen.
  var cached           = 0
  // Tokens of the answer so far. After the first of these tokens, the pending inputs are
  // not prompt tokens: they are the last token, or a few where the cache went back
  // further than the answer (`Steps.checked`).
  var completionTokens = 0
  def hasDecodeRow: Boolean = completionTokens > 0 && pendingCount > 0
  /** Where the last complete turn of the prompt ends, if the prompt has turns. */
  val turnsEnd: Option[Int] = rests.lastOption
  private val marked = mutable.TreeSet.from(rests)
  def restsAt(position: Int): Boolean = marked(position)
  /** Marks a pass end at `position` of the prompt too, so another request can go on from there. */
  def addRest(position: Int): Unit = marked += position
  /** The last marked position within the first `end` inputs, once they are read: a stop,
    * or the end of the prompt.
    */
  def restWithin(end: Int): Option[Int] = if end >= prompt.inputs.length then Some(prompt.inputs.length) else marked.maxBefore(end + 1)
  /** Inputs of the prompt that are read, until the first token of the answer. */
  def read: Int = prompt.inputs.length - pendingCount
  /** How many of `take` inputs a pass from `position` may hold. */
  def upTo(position: Int, take: Int): Int = marked.minAfter(position + 1).fold(take)(rest => Math.min(take, rest - position))

  lazy val ordinaryText: Boolean = prompt.ordinaryText(aloud.isDefined, constrained.isDefined)

  private val utf8  = Utf8Assembler()
  private val stops = StopFilter(request.stop)
  private val text  = new StringBuilder
  // The offsets include text that the stop-string filter still holds. A later callback
  // may contain the rest of the same sampled token.
  private val specials = mutable.ArrayBuffer.empty[SpecialToken]
  private def spans(from: Int): Vector[SpecialToken] =
    if specials.lastOption.forall(_.until <= from) then Vector.empty
    else specials.reverseIterator.takeWhile(_.until > from).filter(_.from < text.length).map(_.relativeTo(from)).toVector.reverse

  // Text of the answer that the caller has not been given yet.
  private val owed = new StringBuilder

  // Moments of the request's life, in nanoseconds; unset until they happen.
  private val arrived     = System.nanoTime()
  private var admitted    = Option.empty[Long]
  private var firstLogits = Option.empty[Long]
  private var firstToken  = Option.empty[Long]

  def start(): Unit = admitted = Some(System.nanoTime())

  /** Notes that the prompt has been read; true the first time. */
  def promptDone(): Boolean =
    val first = firstLogits.isEmpty
    if first then firstLogits = Some(System.nanoTime())
    first

  /** Refuse before the first token. Once output has begun, report the shortage and keep the partial answer. */
  def noCapacity(held: Int)(cut: => Unit): Unit = if !ended then
    val reason = s"no memory to grow the cache beyond $held positions"
    if completionTokens == 0 then reject(Rejection.NoCapacity(s"$reason for a prompt of ${prompt.inputs.length} tokens"))
    else
      Console.err.println(s"$reason, ending the answer after $completionTokens tokens")
      cut

  /** Ends the job without an answer, for a reason the caller has to deal with. What the
    * job had written by then still belongs to the caller (an engine may be closed in the
    * middle of an answer).
    */
  def reject(reason: Rejection): Unit =
    if !ended then
      metrics.rejected.increment()
      // The withheld text may exceed the remaining budget. The refusal must still reach the caller.
      try emit(stops.flush())
      catch case _: ResponseMemory.Exceeded => ()
      Try(deliver()): Unit
      releaseOutput()
      result.complete(Left(reason)): Unit

  /** Ends the job without writing anything more, for a worker that is going away. The
    * caller is told why, and no output callback runs.
    */
  def abandon(reason: Rejection): Unit =
    if !result.isDone then
      metrics.rejected.increment()
      releaseOutput()
      result.complete(Left(reason)): Unit

  /** Ends the job with an error that should not have happened, unless it has ended. A
    * prompt that the available memory cannot hold (`ContextOverflow`) is turned away
    * instead. The caller has to deal with that.
    */
  def fail(error: Throwable): Unit = error match
    case interrupted: Job.ConsumerInterrupted => failed(interrupted.getCause)
    case _: ResponseMemory.Exceeded => abandon(Rejection.ResponseSize)
    case ContextOverflow(needed, available) => reject(Rejection.ContextOverflow(needed, available))
    case _ => failed(error)

  private def failed(error: Throwable): Unit =
    if !ended then
      metrics.failed.increment()
      // What was made before the error still belongs to the caller. If it can no longer be
      // handed on, that would not be a second failure.
      Try(deliver()): Unit
      releaseOutput()
      result.completeExceptionally(error): Unit

  def cancelled: Boolean = scope.exists(_.cancelled) || result.isCancelled
  /** Whether the job is over: answered, turned away or failed. */
  def ended: Boolean =
    result.isDone || terminal.nonEmpty || (scope match
      case Some(work) => work.reason match
        case Some(reason) =>
          result.completeExceptionally(WorkScope.Cancelled(reason))
          true
        case None => false
      case None => false)

  def retired(): Unit =
    releaseOutput()
    terminal.foreach(answer => result.complete(Right(answer)))
    terminal = None

  /** The text is not handed to the caller as it is made, but when `deliver` is called. The
    * scheduler calls `deliver` while the device works on the next step. Otherwise the
    * next step would wait for a caller that prints or sends each piece.
    */
  private def emit(piece: String): Unit =
    if piece.nonEmpty then
      // The result, tool parser, escaped JSON, render and UTF-8 copy can all exist at once.
      memory match
        case Some(claim) => claim.charge(128L + textBytesPerUnit * piece.length)
        case None => ()
      text ++= piece
      owed ++= piece

  /** Hands the caller the text, lens readings and log probabilities made since the last time. */
  def deliver(): Unit =
    if !ended && (owed.nonEmpty || owedTokens.nonEmpty || reading.exists(_.waiting)) then
      val made = if owedTokens.isEmpty then Nil else owedTokens.toVector
      owedTokens.clear()
      val piece = owed.result()
      owed.clear()
      val batch = SampledText(piece, spans(text.length - piece.length))
      output match
        case Some(ring) => ring.offer(ResponsePart.Text(batch, made, reading.fold(Seq.empty)(_.drain())))
        case None =>
          Job.delivering {
            if made.nonEmpty then onTokens(made)
            if piece.nonEmpty then onText(batch)
          }

  /** Does the same as `deliver` in the middle of a pass. An error there ends the job, and
    * the scheduler lets go of it at what would have been its next step.
    */
  def handOn(): Unit =
    try deliver()
    catch case NonFatal(error) => fail(error)

  /** Does the same as `accept` below, after first noting the log probabilities of
    * `token` that the request asks for.
    */
  def accept(token: Int, logits: Array[Float] | Top, inThought: Boolean): Boolean =
    reading.foreach(_.accept(completionTokens, token, logits, silent(token)))
    noteLogProbs(logits, token)
    accept(token, inThought)

  /** Emits the text of `token`; true if a stop string was reached. */
  def accept(token: Int, inThought: Boolean = false): Boolean =
    if firstToken.isEmpty then firstToken = Some(System.nanoTime())
    metrics.tokenGenerated()
    progressed()
    completionTokens += 1
    if request.lens.nonEmpty then generatedTokens += token
    // Tokens that move a spoken answer between words and speech are not its text. Neither
    // is a marker for a picture or a recording that a model samples in the middle of a
    // sentence.
    val special = tokenizer.isSpecial(token)
    val bytes  = if silent(token) || (aloud.isDefined && special) then Array.emptyByteArray else tokenizer.rawBytes(token)
    if completionTokens == 1 && request.strictTool.isDefined then emit("{")
    val decoded = utf8.feed(bytes)
    if decoded.nonEmpty && special && bytes.nonEmpty then
      specials += tokenizer.span(token, text.length + stops.pendingLength + decoded.length)
    val passed = if inThought then StopFilter.Passed(decoded, stopped = false) else stops.feed(decoded)
    emit(passed.text)
    passed.stopped

  /** Counts a frame of speech, which is a step of the answer as a token is. */
  def spoke(): Unit =
    if firstToken.isEmpty then firstToken = Some(System.nanoTime())
    progressed()
    completionTokens += 1

  /** Emits text that was held back as a possible beginning of a stop string. */
  def flush(): Unit = emit(stops.feed(utf8.flush()).text + stops.flush())

  def finish(reason: FinishReason, leftOut: Int = 0, held: Int = 0, stoppedBy: Option[Int] = None,
      stopSequence: Option[String] = stops.matchedStop): Unit =
    deliver()
    promptDone()
    val now     = System.nanoTime()
    val began   = admitted.getOrElse(arrived)
    val read    = firstLogits.getOrElse(now)
    val spoke   = firstToken.getOrElse(now)
    def seconds(from: Long, to: Long) = (to - from) / 1e9
    (if reason == FinishReason.Stop then metrics.stopped else metrics.limited).increment()
    metrics.promptTokens.add(prompt.inputs.length)
    metrics.cachedTokens.add(cached)
    metrics.recordDrafts(drafts)
    metrics.queueWait.record(seconds(arrived, began))
    metrics.promptEval.record(seconds(began, read))
    metrics.duration.record(seconds(arrived, now))
    if completionTokens > 0 then
      metrics.firstToken.record(seconds(arrived, spoke))
      // The first token comes with the prompt; speed is measured over the ones after it.
      if completionTokens > 1 && now > spoke then metrics.generationSpeed.record((completionTokens - 1) / seconds(spoke, now))
    val answer = CompletionResult(
      sampled = SampledText(text.result(), spans(0)),
      finish = reason,
      promptTokens = prompt.inputs.length,
      cachedTokens = cached,
      completionTokens = completionTokens,
      promptMillis = seconds(began, read) * 1e3,
      generationMillis = seconds(read, now) * 1e3,
      queueMillis = seconds(arrived, began) * 1e3,
      firstTokenMillis = seconds(arrived, spoke) * 1e3,
      draftedTokens = drafts.drafted,
      acceptedDraftTokens = drafts.accepted,
      leftOut = leftOut,
      held = held,
      logProbs = entries.toSeq,
      stoppedBy = stoppedBy,
      stopSequence = stopSequence,
      lens = reading.map(_.finish(generatedTokens.toSeq, text.result())),
    )
    if scope.nonEmpty then terminal = Some(answer) else result.complete(Right(answer)): Unit

private object Job:
  private final case class Pending(inputs: Array[Input], from: Int):
    def length: Int = inputs.length - from
    def next: Option[Input] = inputs.lift(from)
    def remaining: Array[Input] = if from == 0 then inputs else inputs.drop(from)
    def passLength(limit: Int): Int = Input.passLength(inputs, from, limit.min(length))

  def delivering(send: => Unit): Unit =
    try send
    catch case e: InterruptedException => throw ConsumerInterrupted(e)

  // A consumer interruption follows the request's ordinary failure and cleanup path.
  private final class ConsumerInterrupted(cause: InterruptedException) extends RuntimeException(cause)

  /** The fewest inputs of a prompt that a mark to go back to has to save. A stop there
    * ends a pass, and reading fewer inputs again takes no longer.
    */
  val LeastGain = 256

  /** The positions in a prompt that a model that cannot go back to every position should be
    * able to return to. They are just after the end of those of the prompt's first two turns
    * that save `LeastGain` inputs more than the stop before, or else just after the end of
    * the first, and just after the end of its last complete turn. These are the points that
    * other conversations and the next turn of this one have in common with this prompt: a
    * template can write a turn of its own before the caller's system message, and the
    * tools into it (Qwen4).
    */
  def resting(prompt: Array[Input], turnEnds: Set[Int]): Seq[Int] =
    val behind = prompt.indices.filter(i => prompt(i).fold(turnEnds)((_, _) => false)).map(_ + 1).filter(_ < prompt.length)
    val shared = behind.take(2).foldLeft(Vector.empty[Int])((stops, end) => if end - stops.lastOption.getOrElse(0) >= LeastGain then stops :+ end else stops)
    ((if shared.isEmpty then behind.take(1) else shared) ++ behind.lastOption).distinct
