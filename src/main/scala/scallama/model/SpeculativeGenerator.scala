package scallama.model

import scallama.sampling.{Distribution, Sampler}
import scala.annotation.{tailrec, unroll}
import scala.collection.mutable

/** Speculative decoding: a small draft model proposes a few tokens. The target model checks
  * them all in one batched pass and keeps the longest acceptable prefix.
  *
  * Acceptance follows speculative sampling (Leviathan et al., Chen et al., 2023). A drafted
  * token `x` is kept with probability `min(1, p(x) / q(x))`, where `p` is the target
  * distribution and `q` is the draft distribution. The first rejected position is redrawn
  * from the excess of `p` over `q`. Thus the output has exactly the distribution that the
  * target alone would produce; with greedy sampling it is the same text. Only the speed
  * depends on how good the draft is.
  */
object SpeculativeGenerator:
  /** The most rows that the target checks in one pass: the last token it accepted and the
    * proposals. Up to this many rows, the row-wise kernels read the weights once for all of
    * them.
    */
  private val MaxBurst = CheckStates.Rows

  /** One generation's counters. The thread that consumes the iterator also updates the
    * counts and times. The result reports drafted and accepted tokens. Metrics also
    * record verification passes and time spent drafting and verifying.
    */
  final class Stats:
    var drafted: Int  = 0
    var accepted: Int = 0
    var verifyPasses: Long = 0
    var draftNanos: Long = 0
    var verifyNanos: Long = 0

    def proposing[A](work: => A): A =
      val start = System.nanoTime()
      try work finally draftNanos += System.nanoTime() - start

    def verifying[A](work: => A): A =
      val start = System.nanoTime()
      verifyPasses += 1
      try work finally verifyNanos += System.nanoTime() - start

  /** A verification keeps a leading run of proposals. A correction or bonus follows it. */
  private[scallama] final case class Burst(ids: Seq[Int], accepted: Int):
    require(accepted >= 0 && accepted <= ids.size)

    /** The tokens, with all accepted proposals counted at once, before the first token is taken. */
    def counted(stats: Stats): Iterator[Int] =
      stats.accepted += accepted
      ids.iterator

    /** The tokens, with an accepted proposal counted only when it is taken. */
    def delivering(stats: Stats): Iterator[Int] =
      ids.iterator.zipWithIndex.map { (id, index) =>
        if index < accepted then stats.accepted += 1
        id
      }

  /** Lazily generates tokens that continue `prompt`. It stops before any token in `stop`,
    * after `maxTokens`, or when the context is full. The target session's cache is reused for
    * the part of `prompt` that it has already evaluated. Use distinct sessions with the same
    * vocabulary. They can belong to the same transformer. Each round checks up to
    * `draftLength` proposals. A split draft can also deliver a bonus token. One thread owns
    * both sessions, the sampler and the counters until it exhausts or abandons the iterator.
    *
    * @param includeStop   deliver the sampled stop ID as the last element for a completion
    *                      reader
    * @param minConfidence the draft stops when its most likely token has less than this
    *                      probability under the plain softmax, before temperature and
    *                      truncation
    */
  def tokens(
      target: Transformer#Session,
      draft: Transformer#Session,
      prompt: Array[Int],
      sampler: Sampler,
      maxTokens: Int,
      stop: Set[Int],
      draftLength: Int,
      minConfidence: Double,
      stats: Stats,
      @unroll includeStop: Boolean = false,
  ): Iterator[Int] =
    val result = bursts(target, draft, prompt, sampler, maxTokens, stop, draftLength, minConfidence, stats).flatMap(_.counted(stats))
    if includeStop then result else result.takeWhile(id => !stop(id))

  private[scallama] def bursts(target: Transformer#Session, draft: Transformer#Session, prompt: Array[Int], sampler: Sampler,
      maxTokens: Int, stop: Set[Int], draftLength: Int, minConfidence: Double, stats: Stats): Iterator[Burst] =
    require(target ne draft, "target and draft need distinct sessions")
    require(prompt.nonEmpty, "prompt is empty")
    require(draftLength >= 1, "draft length must be positive")
    Rounds(target, draft, prompt, sampler, maxTokens, stop, draftLength, minConfidence, stats).bursts

  // A finite alternative has positive mass even when exp underflows or the best probability
  // rounds to 1. Only a sole choice is certain.
  private[model] def confidence(logits: Array[Float], token: Int, minimum: Double): Option[Double] =
    val p = Sampler.probability(logits, token)
    Option.when(p >= minimum && (minimum < 1.0 || logits.count(_.isFinite) == 1))(p)

  /** Decides from the prefix whether to propose. Using the sampled token for the decision
    * would change the distribution of proposals that reach the target's p/q check.
    */
  private[scallama] def proposal(logits: Array[Float], sampler: Sampler, minConfidence: Double): Option[(Int, Distribution)] =
    val q = sampler.distribution(logits)
    val confident = minConfidence <= 0 || confidence(logits, q.tokens.head, minConfidence).isDefined
    Option.when(confident)((sampler.draw(q), q))

  private final case class Guess(id: Int, distribution: Distribution, confidence: Option[Double])

  /** How the target's check of a round of proposals ended. */
  private enum Verdict:
    /** Every proposal was kept. */
    case Kept

    /** A proposal was replaced by a token of the target's own; what followed it is void. */
    case Corrected(token: Int, accepted: Int)

    /** A token that ends the answer appeared. */
    case Ended(token: Int, accepted: Int)

  private enum End:
    case NoRoom
    case Sampled(token: Int)

  /** The state of one generation: what both models have read, and what the target is still
    * owed. It changes round by round, on the engine thread.
    */
  private final class Rounds(
      target: Transformer#Session,
      draft: Transformer#Session,
      prompt: Array[Int],
      sampler: Sampler,
      maxTokens: Int,
      stop: Set[Int],
      draftLength: Int,
      minConfidence: Double,
      stats: Stats,
  ):
    // Only this iterator changes either buffer. The target has read all of history
    // except the pending token. A sampled stop ends the iterator without entering history.
    private val history = mutable.ArrayBuffer.from(prompt)
    private var pending = Option.empty[Int]
    private var ending  = Option.empty[End]
    private val gate = target.splitDraft.map(_.gate(sampler.few))
    // Only a split proposer can omit an unaffordable gap. Its future guesses must continue
    // from the same shortened transcript until the request ends.
    private val conditioning = if gate.isDefined then mutable.ArrayBuffer.from(prompt) else history
    private val few = gate.flatMap(_ => sampler.few)
    private val greedyGate = gate.filter(_ => few.contains(1))
    private val trace = gate.nonEmpty && sys.env.get("SCALLAMA_DENSE_TIMING").contains("1")
    private def emitted = history.length - prompt.length
    // Only the pending token can occupy a row before the proposals.
    private def pendingRows: Int = if pending.isDefined then 1 else 0

    // An exact retained prompt row supplies the first sample before either model runs.
    private val inputs = Input.tokens(prompt)
    private def promptScores(): Distribution =
      val saved = gate.flatMap(_ => target.promptOutput(inputs, target.vocabulary))
      saved match
        case Some(all: Array[Float]) if target.truncate(prompt.length) == prompt.length => sampler.distribution(all)
        case _ =>
          val keep = Math.min(target.commonPrefix(inputs), prompt.length - 1)
          val shared = target.truncate(keep)
          val logits = target.eval(inputs.drop(shared))
          if gate.isDefined then target.savePromptOutput(logits, logits.length): Unit
          sampler.distribution(logits)
    private var next: Distribution = promptScores()

    /** The tokens, round by round, until the answer ends or `maxTokens` are out. */
    def bursts: Iterator[Burst] =
      Iterator.unfold(())(_ => Option.when(ending.isEmpty && emitted < maxTokens)((round(), ())))

    /** One round: the draft proposes, the target checks. Returns the tokens it added. */
    private def round(): Burst =
      val before   = history.length
      val capacity = target.contextSize - history.length
      val bound = if gate.isDefined then Transformer.MaxLogitRows else MaxBurst
      val remaining = (maxTokens - emitted).min(capacity)
      val limit = Math.min(draftLength, Math.min(remaining, bound - pendingRows))
      val accepted =
        if limit <= 0 then
          ending = Some(End.NoRoom)
          0
        else if history.length >= draft.contextSize || (gate.isDefined && (pending.isEmpty || remaining == 1)) then
          plainStep()
          0
        else draftStep(limit, remaining)
      Burst(history.view.drop(before).toVector ++ ending.collect { case End.Sampled(id) => id }, accepted)

    // The target must be able to undo each proposed row. A split draft leaves one
    // extra output position for the bonus token when all proposals are accepted.
    private def reserveDraft(limit: Int, remaining: Int): Int =
      val room = (1 to limit.min(if gate.nonEmpty then remaining - 1 else remaining))
        .takeWhile(k => target.history.takesBack(k + pendingRows, keepNew = pendingRows))
        .lastOption
        .getOrElse(0)
      target.capacity.proposalRoom(pendingRows, room.min(draft.contextSize - history.length))

    private def draftStep(limit: Int, remaining: Int): Int =
      val before = history.length
      val draftRoom = reserveDraft(limit, remaining)
      val k = gate.fold(draftRoom)(_.start(draftRoom, emitted, greedyGate.nonEmpty))
      val start = System.nanoTime()
      val guesses =
        if k == 0 then Vector.empty
        else
          try stats.proposing(propose(k, start))
          catch case _: ContextOverflow => Vector.empty
      stats.drafted += guesses.length
      val use = greedyGate.fold(guesses.length)(_.verify(guesses.flatMap(_.confidence), System.nanoTime() - start))
      if use < draftRoom then target.capacity.keepReserved(pendingRows + use)
      val kept =
        if use > 0 then verify(guesses.take(use))
        else
          plainStep(guesses.headOption)
          0
      if k > 0 then gate.foreach(_.completed(before - prompt.length, System.nanoTime() - start, history.length - before, kept))
      if trace then Console.err.println(s"Dense draft position=$before proposed=${guesses.size} verified=$use accepted=$kept")
      kept

    /** Reuse the draft's prefix, then skip only the rows the split draft cannot afford. */
    private def draftInputs(limit: Int): Array[Int] =
      val salt = target.history.cacheSalt
      if draft.history.cacheSalt != salt then
        draft.truncate(0): Unit
        draft.history.cacheSalt = salt
      val common = draft.commonPrefix(Input.tokens(conditioning.toArray)).min(conditioning.length - 1)
      val known = draft.truncate(common)
      val gap = conditioning.length - known - 1
      for price <- gate do
        val omit = gap - price.catchup(limit, gap)
        if omit > 0 then conditioning.remove(known, omit)
      conditioning.drop(known).toArray

    private def guess(ids: Array[Int]): Option[Guess] =
      val start = System.nanoTime()
      val result = if greedyGate.nonEmpty then
        val logits = draft.eval(Input.tokens(ids))
        val q = sampler.distribution(logits)
        val id = q.tokens.head
        confidence(logits, id, minConfidence).map(p => Guess(id, q, Some(p)))
      else few match
        case Some(top) if minConfidence <= 0 && ids.length == 1 =>
          val q = sampler.distribution(draft.evalEachTop(ids, top).head)
          Some(Guess(sampler.draw(q), q, None))
        case _ => proposal(draft.eval(Input.tokens(ids)), sampler, minConfidence).map((id, q) => Guess(id, q, None))
      // Catch-up belongs in the elapsed round. Only a step with a single input token records
      // the time of one draft step.
      if ids.length == 1 then gate.foreach(_.proposed(System.nanoTime() - start))
      result

    private def propose(limit: Int, start: Long): Vector[Guess] =
      @tailrec def ahead(ids: Array[Int], made: Vector[Guess]): Vector[Guess] =
        guess(ids) match
          case None => made
          case Some(g) =>
            val now = made :+ g
            val end = greedyGate.fold(limit)(_.lookahead(limit, now.flatMap(_.confidence), System.nanoTime() - start))
            if stop(g.id) || now.size >= end then now else ahead(Array(g.id), now)
      ahead(draftInputs(limit), Vector.empty)

    private def accept(token: Int): Unit =
      history += token
      if gate.isDefined then conditioning += token: Unit

    private def verified[A](n: Int)(run: => A): A =
      val before = stats.verifyNanos
      val result = stats.verifying(run)
      gate.foreach(_.verified(n, stats.verifyNanos - before))
      result

    private def distributions(inputs: Array[Int]): Int => Distribution = few match
      case Some(k) =>
        val rows = verified(inputs.length)(target.evalEachTop(inputs, k, decode = gate.nonEmpty))
        i => sampler.distribution(rows(i))
      case None =>
        val rows = verified(inputs.length)(if gate.isDefined then target.decodeEach(inputs) else target.evalEach(inputs))
        i => sampler.distribution(rows(i))

    /** One ordinary decoding step of the target, for when the draft has nothing to offer. */
    private def plainStep(shadow: Option[Guess] = None): Unit =
      val p = pending match
        case Some(token) =>
          if few.nonEmpty then distributions(Array(token))(0)
          else sampler.distribution(verified(1)(target.eval(Array(Input.token(token)))))
        case _ => next
      if !target.capacity.roomForNext then ending = Some(End.NoRoom)
      else
        val token = sampler.draw(p)
        // An ordinary greedy target step also judges the first candidate for free.
        for guess <- shadow; price <- greedyGate do
          price.checked(0, guess.id == token, guess.confidence)
          if trace then Console.err.println(s"Dense draft singleton position=${history.length} match=${guess.id == token}")
        if stop(token) then
          ending = Some(End.Sampled(token))
          pending = None
        else
          accept(token)
          pending = Some(token)

    private def verify(proposals: Seq[Guess]): Int =
      // One target pass over the pending token and all proposals.
      val inputs = pending.toArray ++ proposals.map(_.id)
      val rows = distributions(inputs)
      checkProposals(proposals, rows) match
        case Verdict.Kept =>
          pending = None
          next = rows(inputs.length - 1)
          if gate.isDefined && emitted < maxTokens && history.length < target.contextSize then plainStep()
          proposals.length
        case Verdict.Corrected(token, accepted) =>
          // The target keeps what it evaluated up to the rejection; the correction is pending.
          val keep = history.length
          accept(token)
          val kept = target.truncate(keep)
          if kept < keep then stats.verifying(target.eval(Input.tokens(history.slice(kept, keep).toArray))): Unit
          pending = Some(history.last)
          accepted
        case Verdict.Ended(token, accepted) =>
          ending = Some(End.Sampled(token))
          target.truncate(Math.min(target.position, history.length)): Unit
          accepted

    private def checkProposals(proposals: Seq[Guess], rows: Int => Distribution): Verdict =
      /** The target's distribution for the position of proposal `i`. */
      def targetAt(i: Int): Distribution =
        if pending.isEmpty && i == 0 then next else rows(i - 1 + pendingRows)

      /** Checks the proposals from `i` on. A proposal is kept with probability p/q. The first
        * proposal that is not kept is redrawn from the excess of the target over the draft.
        */
      @scala.annotation.tailrec
      def check(i: Int): Verdict =
        if i == proposals.length then Verdict.Kept
        else
          val Guess(token, q, confidence) = proposals(i)
          val p = targetAt(i)
          val accepted = sampler.uniform() * q.prob(token) < p.prob(token)
          gate.foreach(_.checked(i, accepted, confidence))
          if !accepted then
            val correction = sampler.drawExcess(p, q)
            if stop(correction) then Verdict.Ended(correction, i)
            else Verdict.Corrected(correction, i)
          else if stop(token) then Verdict.Ended(token, i + 1)
          else
            accept(token)
            check(i + 1)

      check(0)
