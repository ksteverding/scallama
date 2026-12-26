package scallama.model.inkling2

import java.util.Arrays
import scallama.argMax

/** The state of a sequence every cache slot of the family holds: one slot per place a layer
  * can run — the physical layers, and one more per pass above the first.
  */
final case class LoopState(slots: Vector[SlotState])

object LoopState:

  /** The state of a sequence the loop has never seen: every slot empty. */
  def empty(c: Inkling2Config): LoopState =
    LoopState(Vector.fill(c.slotCount)(SlotState.empty(c)))

/** What one forward pass leaves behind: the logits of every token — `vocabUnpadded` floats
  * each, the padded rows dropped — the per-token output of the visit that ran in each cache
  * slot, indexed by slot number, the slots' state once the pass has carried its batch
  * into them, and by how much each token chose its experts in each slot's visit
  * (`Inkling2Ffn.clearance`).
  */
final case class LoopResult(
    logits: IndexedSeq[Array[Float]],
    layerOut: Vector[IndexedSeq[Array[Float]]],
    state: LoopState,
    clearance: Vector[IndexedSeq[Float]],
)

/** One step of greedy decoding: the token that won it, and its own logit. */
final case class GreedyStep(token: Int, logit: Float)

object Inkling2Loop:

  /** The bank a pass above the first listens to: the blocks the previous pass pushed after
    * its first — the one it shares with the current pass — and the state it ended on.
    */
  private final case class Bank(blocks: Vector[IndexedSeq[Array[Float]]], out: IndexedSeq[Array[Float]])

  /** What the assembly threads through its layers: the residual stream and the residual
    * blocks, the slot states with the layer output per slot. `layerOut` and `clearance` start
    * empty at every slot and are filled once, by the only visit that runs there.
    */
  private final case class Carried(
      cur: IndexedSeq[Array[Float]],
      blocks: Vector[IndexedSeq[Array[Float]]],
      slots: Vector[SlotState],
      layerOut: Vector[IndexedSeq[Array[Float]]],
      clearance: Vector[IndexedSeq[Float]],
  )

  /** The whole forward pass of the family: the embedding, the prelude, every pass of the
    * loop — each restarted from the prelude, and every pass above the first steered by the
    * messages mixed out of the previous pass's bank — the tail that continues the last pass,
    * and the output head on what the last layer left.
    */
  def forward(
      w: Inkling2Weights,
      tokens: IndexedSeq[Int],
      positions: IndexedSeq[Int],
      state: LoopState,
  ): LoopResult =
    val c       = w.config
    val emptyOut = Vector.fill(c.slotCount)(IndexedSeq.empty[Array[Float]])
    val start    = Carried(embed(c, w, tokens), Vector.empty, state.slots, emptyOut, Vector.fill(c.slotCount)(IndexedSeq.empty[Float]))

    val prelude = run(c, w, start, positions, (0 until c.coreStart), il => il, _ => None)

    // Every pass starts again from the prelude; the slots and the layer outputs of the
    // earlier passes and the prelude are carried along, each pass filling its own.
    val (afterPasses, _) = (0 until c.nPasses).foldLeft((prelude, Option.empty[Bank])) {
      case ((th, bank), p) =>
        val passStart = th.copy(cur = prelude.cur, blocks = prelude.blocks)
        val done       = run(c, w, passStart, positions, (c.coreStart until c.coreEnd),
          slotOfPass(c, p), messagesOf(c, w, p, bank))
        (done, Some(Bank(done.blocks.drop(prelude.blocks.size + 1), done.cur)))
    }

    // The tail continues the last pass: no reset of the residual stream or the blocks.
    val tail = run(c, w, afterPasses, positions, (c.coreEnd until c.nLayer), il => il, _ => None)
    LoopResult(head(c, w, tail.blocks, tail.cur), tail.layerOut, LoopState(tail.slots), tail.clearance)

  /** Greedy decoding: the whole prompt first, then one token at a time, each step the best
    * token of the last logits and the logit that won it, with the state carried between the
    * forwards.
    */
  def greedy(w: Inkling2Weights, prompt: IndexedSeq[Int], steps: Int): IndexedSeq[GreedyStep] =
    if steps <= 0 then Vector.empty
    else
      val first        = forward(w, prompt, (0 until prompt.length).toVector, LoopState.empty(w.config))
      val start        = pick(first.logits(prompt.length - 1))
      val carried = (1 until steps).foldLeft((Vector(start), first.state, start.token)) {
        case ((picked, st, prev), step) =>
          val res     = forward(w, Vector(prev), Vector(prompt.length + step - 1), st)
          val chosen  = pick(res.logits(0))
          (picked :+ chosen, res.state, chosen.token)
      }
      carried._1

  /** The best token of a logits vector, as the step that took it. */
  private def pick(logits: Array[Float]): GreedyStep =
    val id = argMax(logits)
    GreedyStep(id, logits(id))

  /** The cache slot a core layer of pass `p` runs in: the physical slot in the first pass,
    * one of the loop's own slots in every pass above it.
    */
  private def slotOfPass(c: Inkling2Config, p: Int): Int => Int =
    if p == 0 then (ip => ip)
    else (ip => c.nLayer + (p - 1) * (c.coreEnd - c.coreStart) + (ip - c.coreStart))

  /** The messages of the core layers of pass `p`: none in the first pass, and in every pass
    * above it the four rows mixed out of the bank the previous pass ended on — its blocks
    * after their first, and its final state.
    */
  private def messagesOf(c: Inkling2Config, w: Inkling2Weights, p: Int,
      bank: Option[Bank]): Int => Option[IndexedSeq[Array[Array[Float]]]] =
    bank match
      case None => (_ => None)
      case Some(b) =>
        (ip =>
          val query = w.loop(ip - c.coreStart).msgQuery
          Some(b.out.indices.map { t => Inkling2Mix.mix(b.blocks.map(_(t)), b.out(t), query, 4) }))

  /** Runs the layer positions `ips`: each position visits its layer — the position is the
    * physical layer and its place in its pass — reads the slot `slot(ip)` and leaves its
    * output and its new slot state there.
    */
  private def run(c: Inkling2Config, w: Inkling2Weights, t: Carried, positions: IndexedSeq[Int],
      ips: Seq[Int], slot: Int => Int,
      messages: Int => Option[IndexedSeq[Array[Array[Float]]]]): Carried =
    ips.foldLeft(t) { (th, ip) =>
      val il = slot(ip)
      val v  = Inkling2Visit.visit(c, w, ip, ip, th.cur, th.blocks, positions, th.slots(il), messages(ip))
      Carried(v.cur, v.blocks, th.slots.updated(il, v.state), th.layerOut.updated(il, v.cur), th.clearance.updated(il, v.clearance))
    }

  /** The per-token input of layer 0: the embedding row of each token, normalized and scaled
    * by the embedding norm, channel by channel.
    */
  private def embed(c: Inkling2Config, w: Inkling2Weights,
      tokens: IndexedSeq[Int]): IndexedSeq[Array[Float]] =
    tokens.indices.map { t =>
      val id   = tokens(t)
      val row  = Arrays.copyOfRange(w.tokEmbd, id * c.nEmbd, id * c.nEmbd + c.nEmbd)
      val norm = Inkling2Ops.rmsNorm(row, None, c.rmsEps)
      Array.tabulate(c.nEmbd)(i => norm(i) * w.tokNorm(i))
    }

  /** The output head per token: the residual mix over every block and the last state, the
    * final norm, the logits of the padded vocabulary — soft-capped when the model caps them —
    * of which the real vocabulary survives.
    */
  private def head(c: Inkling2Config, w: Inkling2Weights, blocks: Vector[IndexedSeq[Array[Float]]],
      cur: IndexedSeq[Array[Float]]): IndexedSeq[Array[Float]] =
    cur.indices.map { t =>
      val mixed  = Inkling2Mix.mix(blocks.map(_(t)), cur(t), w.outputResQuery, 1)(0)
      val normed = Inkling2Ops.rmsNorm(mixed, Some(w.outputNorm), c.rmsEps)
      val raw    = Inkling2Ops.matvec(w.output, c.nEmbd, c.vocabPadded, normed)
      val capped =
        if c.finalSoftcap != 0 then raw.map(x => Inkling2Ops.softcap(x, c.finalSoftcap)) else raw
      Arrays.copyOf(capped, c.vocabUnpadded)
    }
