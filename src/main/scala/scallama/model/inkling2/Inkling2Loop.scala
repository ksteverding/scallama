package scallama.model.inkling2

import java.util.Arrays
import scallama.argMax

/** The state that every cache slot of the family holds for a sequence: one slot for each
  * place where a layer can run. There is one slot for each physical layer, and one more for
  * each core layer in every pass above the first.
  */
final case class LoopState(slots: Vector[SlotState])

object LoopState:

  /** The state of a sequence the loop has never seen: every slot empty. */
  def empty(c: Inkling2Config): LoopState =
    LoopState(Vector.fill(c.slotCount)(SlotState.empty(c)))

/** What one forward pass leaves behind: the logits of every token, `vocabUnpadded` floats
  * each with the padded rows dropped; the per-token output of the call that ran in each
  * cache slot, indexed by slot number; the slots' state once the pass has carried its batch
  * into them; and by how much each token chose its experts in each slot's call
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

  /** The bank that a pass above the first reads: the blocks that the previous pass pushed
    * after its first block, which it shares with the current pass, and the state it ended on.
    */
  private final case class Bank(blocks: Vector[IndexedSeq[Array[Float]]], out: IndexedSeq[Array[Float]])

  /** What the forward pass carries through its layers: the residual stream, the residual
    * blocks, and the slot states, with the layer output for each slot. `layerOut` and
    * `clearance` start empty for every slot, and the only call that runs there fills them once.
    */
  private final case class Carried(
      cur: IndexedSeq[Array[Float]],
      blocks: Vector[IndexedSeq[Array[Float]]],
      slots: Vector[SlotState],
      layerOut: Vector[IndexedSeq[Array[Float]]],
      clearance: Vector[IndexedSeq[Float]],
  )

  /** The whole forward pass of the family. It runs the embedding, the prelude, every pass of
    * the loop, the tail that continues the last pass, and the output head on what the last
    * layer left. Every loop pass restarts from the prelude, and every pass above the first is
    * steered by the messages mixed out of the previous pass's bank.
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

    // Every pass starts again from the prelude. The slots and the layer outputs of the prelude
    // and the earlier passes are carried along, and each pass fills its own.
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

  /** Greedy decoding: the whole prompt first, then one token at a time. Each step takes the
    * best token of the last logits and the logit that won it, and carries the state from one
    * forward pass to the next.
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

  /** The best token of a logits vector, and its logit, as a greedy step. */
  private def pick(logits: Array[Float]): GreedyStep =
    val id = argMax(logits)
    GreedyStep(id, logits(id))

  /** The cache slot where a core layer of pass `p` runs: the slot of the physical layer in the
    * first pass, and one of the loop's own slots in every pass above it.
    */
  private def slotOfPass(c: Inkling2Config, p: Int): Int => Int =
    if p == 0 then (ip => ip)
    else (ip => c.nLayer + (p - 1) * (c.coreEnd - c.coreStart) + (ip - c.coreStart))

  /** The messages of the core layers in pass `p`: none in the first pass. In every pass above
    * it, they are the four rows for each token mixed out of the bank that the previous pass
    * ended on: its blocks after the first, and its final state.
    */
  private def messagesOf(c: Inkling2Config, w: Inkling2Weights, p: Int,
      bank: Option[Bank]): Int => Option[IndexedSeq[Array[Array[Float]]]] =
    bank match
      case None => (_ => None)
      case Some(b) =>
        (ip =>
          val query = w.loop(ip - c.coreStart).msgQuery
          Some(b.out.indices.map { t => Inkling2Mix.mix(b.blocks.map(_(t)), b.out(t), query, 4) }))

  /** Runs the layer positions in `ips`. Each position calls its layer: the position is the
    * physical layer and its place in its pass. It reads the slot `slot(ip)` and leaves its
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

  /** The per-token input of layer 0: each token's embedding row, normalized and then scaled
    * channel by channel by the embedding norm.
    */
  private def embed(c: Inkling2Config, w: Inkling2Weights,
      tokens: IndexedSeq[Int]): IndexedSeq[Array[Float]] =
    tokens.indices.map { t =>
      val id   = tokens(t)
      val row  = Arrays.copyOfRange(w.tokEmbd, id * c.nEmbd, id * c.nEmbd + c.nEmbd)
      val norm = Inkling2Ops.rmsNorm(row, None, c.rmsEps)
      Array.tabulate(c.nEmbd)(i => norm(i) * w.tokNorm(i))
    }

  /** The output head for each token: the residual mix over every block and the last state,
    * then the final norm, then the logits of the padded vocabulary, soft-capped when the
    * model caps them. Only the real vocabulary survives.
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
