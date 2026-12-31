package scallama.model

import scala.annotation.tailrec
import scala.util.Using

/** Times complete target passes, including their output, per request. A prediction layer
  * also reads the target states of the previous round before its first proposal.
  */
private[model] object DenseRounds:
  def elapsed(work: => Unit): Long =
    val started = System.nanoTime()
    work
    (System.nanoTime() - started).max(1L)

  def check[M <: Transformer & Singleton](proposer: Proposer[M], cost: DenseDraftCost, context: Int, limit: Int): Unit =
    val model: proposer.model.type = proposer.model
    val lanes = cost.lanes
    val last = limit.min(context - 1).min(model.maxPass / lanes - 1)
    require(last > 0, "no room to check a proposal")
    val separate = lanes == 2 && model.placement.exists(_.separatePair)
    val prefix = if context > last + 1 then 1 else 0
    Using.Manager { use =>
      val sessions = Vector.fill(lanes)(use(model.newSession(prefix + last + 1)))
      if prefix > 0 then
        model.evalTogetherTop(sessions.map(_ -> Array(Input.token(0))), Sources.none, 1): Unit
        if model.config.remembers then sessions.foreach(_.mark())
      def pass(rows: Int): Long =
        sessions.foreach(_.truncate(prefix))
        val inputs = sessions.map(_ -> Input.tokens(new Array[Int](rows)))
        val asked = Vector.fill(lanes)(rows)
        val nanos = elapsed {
          if rows == 1 && separate then inputs.foreach(p => model.evalTogetherTop(Seq(p), Sources.none, 1))
          else model.evalTogetherEach(inputs, Sources.none, asked, Some(1), () => (), decode = separate): Unit
        }
        // Accept the whole check before rewinding to the warm prefix for the next trial.
        if model.config.remembers && rows > 1 then sessions.foreach(s => s.truncate(s.position))
        nanos
      def time(work: => Long) = cost.sample(sessions.head)(work) / lanes
      cost.verified(1, time(pass(1)))
      def measure(k: Int): Unit =
        cost.verified(k + 1, time(pass(k + 1)))
        if proposer.alone then
          val session = sessions.head
          val step = time {
            elapsed {
              proposer.follow(session, k + 1, Some(0))
              proposer.draftBatch(Seq(proposer.Start(session, k, 0)), k, Some(1))((_, _) => Some(0))
            }
          }
          cost.proposed(k, step)
      @tailrec def best(): Unit =
        val k = cost.bestWidth(last)
        if !cost.checked(k + 1) then
          measure(k)
          best()
      if proposer.alone then (1 to last).foreach(measure) else best()
    }.get
