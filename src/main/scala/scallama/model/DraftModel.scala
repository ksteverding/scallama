package scallama.model

import scallama.Top
import scallama.backend.{Closing, KvLost}
import scala.annotation.tailrec
import scala.collection.mutable.ArrayDeque

/** A small model that drafts for several sequences of `model` in the passes they share. It has the
  * vocabulary of `model` and reads each sequence for itself, into a sequence of its own. So it
  * needs nothing of what the passes of `model` compute, and it can start behind any text: it
  * compares what it has read with what the sequence holds now, and reads on from where the two part.
  * That is how it gets past a token that was not kept, and from one request to the next.
  *
  * It reads along while `model` reads a prompt, and while nothing is drafted: some rows after a
  * pass, so that no request waits for a long text to be read at once. A sequence it is far
  * behind is not drafted for.
  *
  * The sequences of `model` and their passes come first for the memory of the device. Where they
  * find none and nothing else can give any, the draft model gives back all it has there (`giveBack`).
  *
  * @param load      makes the small model, on the backend of `model`
  * @param slots     the most sequences that are followed at a time
  * @param proposals the most tokens drafted for a sequence before they are checked
  * @param sure      the least share of the likeliest token with which a draft goes on
  */
private[scallama] final class DraftModel[M <: Transformer & Singleton](
    val model: M, load: => Transformer, slots: Int, proposals: Int, sure: Double,
) extends Proposer[M]:
  import DraftModel.*

  /** What it has on the device: the small model, and the sequences it reads. */
  private final class Loaded(val small: Transformer):
    /** A sequence and what the small model has read of it. After `compared`, `own` holds inputs of
      * `sequence` alone, from the first one on.
      */
    final case class Reading(own: small.Session, sequence: Transformer#Session):
      def behind: Int = sequence.position - own.position
      /** Whether `own` can hold what the sequence has and a draft behind it. */
      def fits: Boolean = sequence.position + proposals <= own.contextSize
      /** The next inputs of the sequence to read, at most `rows`. */
      def missing(rows: Int): Array[Input] =
        val from = own.position
        Array.tabulate(behind.min(rows))(i => sequence.history(from + i))

    type Part = (small.Session, Array[Input])

    // The sequence that was followed last comes first, and a new one takes the place of the last.
    private var readings = Vector.empty[Reading]
    private val spare = ArrayDeque.empty[small.Session]

    /** On a split target the planner reserved every draft cache before the first request. */
    def prepare(context: Int): Unit =
      for _ <- 0 until slots do spare.append(small.newSession(context, paged = false, first = context, cuts = false, pages = false))
      for cost <- model.placement.flatMap(_.draft) do
        val sessions = spare.take(cost.lanes).toVector
        // After complete acceptance the previous draft's last guess is still unread.
        // The next step takes that row and the bonus token. Later steps take one each.
        val prefix = if sessions.head.contextSize > 2 then 1 else 0
        if prefix > 0 then scores(sessions.map(_ -> Array(Input.token(0))), Some(1)): Unit
        def time(rows: Int): Double =
          val parts = sessions.map(_ -> Input.tokens(new Array[Int](rows)))
          cost.sample(sessions.head) {
            sessions.foreach(_.truncate(prefix))
            DenseRounds.elapsed { scores(parts, Some(1)): Unit }
          } / sessions.size
        val step = time(1)
        val first = time(2)
        for k <- 1 to proposals do cost.proposed(k, first + (k - 1) * step)
        sessions.foreach(_.truncate(0))

    private def acquire(context: Int): small.Session =
      if readings.sizeIs >= slots then readings.last.own
      else if model.placement.nonEmpty then spare.removeHead()
      else small.newSession(context)

    /** So few rows are read together with the next token when a draft begins. */
    val near: Int = Near.min(small.maxPass - 1)

    def of(session: Transformer#Session): Option[Reading] = readings.find(_.sequence eq session)

    /** What was read of `session`, without the rows it no longer has. */
    def compared(session: Transformer#Session): Reading =
      releaseGone()
      val stayed = session.history.stayed
      session.history.noted()
      val before = of(session)
      val now    = before.getOrElse(Reading(acquire(session.contextSize), session))
      val own    = now.own
      val salt   = session.history.cacheSalt
      if own.history.cacheSalt != salt then
        own.truncate(0): Unit
        own.history.cacheSalt = salt
      val known = if before.isEmpty then 0 else stayed.min(own.position)
      own.truncate(own.history.commonPrefix(session.history, from = known)): Unit
      readings = now +: readings.filterNot(_.own eq own)
      now

    /** Gives back its own sequences of those that the scheduler gave up. */
    def releaseGone(): Unit =
      val (used, gone) = readings.partition(_.sequence.usable)
      readings = used
      if model.placement.nonEmpty then spare ++= gone.map(_.own)
      else Closing.inOrder(gone.map(reading => () => reading.own.release())*)

    /** Reads at most `rows` further inputs. Nobody asks for the scores behind them. */
    def readOn(reading: Reading, rows: Int): Unit =
      reading.missing(rows).grouped(small.maxPass).foreach(part => small.evalTogetherTop(Seq(reading.own -> part), Sources.none, 1))

    /** What a draft reads first: the few rows that it lacks and the token of `start`. */
    def begin(start: Start): Part =
      val reading = of(start.session).get
      reading.own -> (reading.missing(near) :+ Input.token(start.token))

    /** What follows the last input of each part, in as few passes as hold them. */
    def scores(parts: IndexedSeq[Part], k: Option[Int]): IndexedSeq[Array[Float] | Top] =
      def pass(together: Vector[Part]): IndexedSeq[Array[Float] | Top] =
        k.fold[IndexedSeq[Array[Float] | Top]](small.evalTogether(together))(small.evalTogetherTop(together, Sources.none, _))
      parts.foldLeft(Vector.empty[Vector[Part]]) {
        case (before :+ last, part) if (last :+ part).map(_(1).length).sum <= small.maxPass => before :+ (last :+ part)
        case (before, part) => before :+ Vector(part)
      }.flatMap(pass)

    def release(): Unit = Closing.inOrder((readings.map(_.own) ++ spare).map(session => () => session.release())*)

  private val loaded = Dispensable(model.backend, "the draft model")(Loaded(load))

  override def giveBack(): Boolean = loaded.giveBack(_.release())

  /** Runs `work` with what it has on the device. A sequence of its own that cannot grow found no
    * memory, as `follows` has seen to it that its context is long enough.
    */
  private def reading(work: Loaded => Unit): Unit =
    val refused =
      try { loaded.use(work); false }
      catch case _: (ContextOverflow | KvLost) => true
    if refused then giveBack(): Unit

  override def most: Int = if loaded.held.isEmpty then 0 else proposals

  override def minConfidence: Option[Double] = Some(sure)

  override def cacheBytes(positions: Int): Long =
    if model.placement.flatMap(_.proposer).nonEmpty then 0L else loaded.held.fold(0L)(_.small.cacheBytes(positions))

  override def follows(session: model.Session): Boolean =
    loaded.held.exists(on => on.of(session).exists(now => now.behind <= on.near && now.fits))

  override def follow(session: model.Session, kept: Int, next: Option[Int], first: Int): Unit = reading { on =>
    val now = on.compared(session)
    if now.behind > on.near && now.fits then on.readOn(now, kept.max(CatchUp))
  }

  override def rehearse(context: Int): Unit = model.placement match
    case Some(split) =>
      loaded.use(_.prepare(context))
      split.confirmRounds(this, context)
    case None =>
      super.rehearse(context)
      loaded.use(_.releaseGone())

  def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit = reading { on =>
    val parts = starts.map(on.begin).toIndexedSeq
    @tailrec def step(reads: IndexedSeq[(Int, Array[Input])], left: Int): Unit =
      if reads.nonEmpty && left > 0 then
        val scores = on.scores(reads.map((i, inputs) => parts(i)(0) -> inputs), k)
        step(reads.map(_(0)).zip(scores).flatMap((i, row) => propose(i, row).map(token => i -> Input.tokens(Array(token)))), left - 1)
    step(parts.indices.map(i => i -> parts(i)(1)), length)
  }

private[scallama] object DraftModel:
  /** A draft begins with at most this many rows that the small model has not read yet. Fewer would have it
    * read along more often while nothing is drafted.
    */
  private val Near = 32

  /** The rows it catches up after a pass. It takes more only after a pass that read more. */
  private val CatchUp = 256
