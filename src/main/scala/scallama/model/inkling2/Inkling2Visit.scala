package scallama.model.inkling2

import scallama.loop

/** One call of one layer of the inkling2 loop family: what the call leaves in the residual
  * stream for each token; the residual blocks after the call, one saved state per token
  * per block, oldest first, in the order the blocks were pushed; the cache slot's state
  * once the call has carried its batch into it; and by how much each token chose its
  * experts (`Inkling2Ffn.clearance`).
  */
final case class LayerCall(
    cur: IndexedSeq[Array[Float]],
    blocks: Vector[IndexedSeq[Array[Float]]],
    state: SlotState,
    clearance: IndexedSeq[Float],
)

object Inkling2Visit:

  /** One call of one layer for a batch of tokens of one sequence. The layer mixes its
    * attention and feed-forward inputs from the saved blocks and the residual stream,
    * attends over its cache slot, updates the block bookkeeping for its position in its
    * pass, runs the routed experts and then the short convolution, and returns the result.
    * `phys` is the physical layer whose weights run. `ip` is the layer's position in its
    * pass: the physical layer's own number in the prelude and the tail, restarting at
    * `coreStart` in every pass of the loop. That position decides the block bookkeeping.
    * `messages` holds, for each token, the four loop messages of a core layer in a pass
    * above the first, whose loop weights are `w.loop(phys - coreStart)`. It is `None` for
    * every call that runs without them.
    */
  def visit(
      c: Inkling2Config,
      w: Inkling2Weights,
      phys: Int,
      ip: Int,
      cur: IndexedSeq[Array[Float]],
      blocks: Vector[IndexedSeq[Array[Float]]],
      positions: IndexedSeq[Int],
      state: SlotState,
      messages: Option[IndexedSeq[Array[Array[Float]]]],
  ): LayerCall =
    val layer = w.layers(phys)
    val swa   = c.isSwa(phys)
    val loop  = messages.map(_ => w.loop(phys - c.coreStart))

    val (qIn, kIn, vIn) =
      cur.indices.map(t => attentionInputs(c, layer, swa, loop, messages, cur(t), blocks, t)).unzip3
    val (attnOut, st1) = Inkling2Attention.run(c, layer, swa, qIn, kIn, vIn, positions, state)

    // At a block start, the call saves its input as a block and uses the attention output
    // alone as the feed-forward input. Every other call adds the attention residual and
    // saves nothing. The feed-forward mix below sees the blocks after the push.
    val blockStart = ip % c.attnResBlockSize == 0
    val newBlocks  = if blockStart then blocks :+ cur else blocks
    val ffnInp     = if blockStart then attnOut
                     else cur.indices.map(t => add(cur(t), attnOut(t)))

    val fed = ffnInp.indices.map { t =>
      val mixed = Inkling2Mix.mix(newBlocks.map(_(t)), ffnInp(t), layer.ffnResQuery, 1)(0)
      val gated = (messages, loop) match
        case (Some(msgs), Some(l)) =>
          Inkling2Mix.control(mixed, msgs(t)(3), l.ctrlDown(3), l.ctrlGain(3), l.ctrlForget(3), c.gateRank)
        case _ =>
          mixed
      Inkling2Ops.rmsNorm(gated, Some(layer.ffnNorm), c.rmsEps)
    }
    val moe            = fed.map(Inkling2Ffn.experts(c, layer, _))
    val (ffn, history) = Inkling2Ffn.postConv(c, layer, moe, st1.history)
    val out            = ffnInp.indices.map(t => add(ffnInp(t), ffn(t)))
    LayerCall(out, newBlocks, st1.copy(history = history), fed.map(Inkling2Ffn.clearance(c, layer, _)))

  /** The three attention inputs of one token. They come from a mix over the blocks and the
    * layer's input, the controller that a looped core call runs on each mixed row, and the
    * input norm. A windowed layer mixes one row, uses it for all three inputs and
    * normalizes it once with its shared norm. A full layer mixes three rows, one per input,
    * and normalizes each with the input norm of its own projection. The first layer owns no
    * residual queries and never runs with messages; it normalizes its raw input: once with
    * its shared norm when it is windowed, per projection when it is full.
    */
  private def attentionInputs(
      c: Inkling2Config,
      layer: Inkling2Layer,
      swa: Boolean,
      loop: Option[Inkling2LoopLayer],
      messages: Option[IndexedSeq[Array[Array[Float]]]],
      inp: Array[Float],
      blocks: Vector[IndexedSeq[Array[Float]]],
      t: Int,
  ): (Array[Float], Array[Float], Array[Float]) =
    layer.attnResQuery match
      case None =>
        // A layer without residual queries reads no blocks and runs no controller. A
        // windowed layer has one shared norm for all three inputs. A full layer has the
        // input norm of each projection, each applied to the raw input.
        if swa then
          val x = Inkling2Ops.rmsNorm(inp, layer.attnNorm, c.rmsEps)
          (x, x, x)
        else
          (
            Inkling2Ops.rmsNorm(inp, layer.attnQInpNorm, c.rmsEps),
            Inkling2Ops.rmsNorm(inp, layer.attnKInpNorm, c.rmsEps),
            Inkling2Ops.rmsNorm(inp, layer.attnVInpNorm, c.rmsEps),
          )
      case Some(query) =>
        val rows = Inkling2Mix.mix(blocks.map(_(t)), inp, query, if swa then 1 else 3)
        val normed = Vector.tabulate(3) { j =>
          val row = rows(if swa then 0 else j)
          // The controller runs when this call carries messages: mix, then control, then norm.
          val gated = (messages, loop) match
            case (Some(msgs), Some(l)) =>
              Inkling2Mix.control(row, msgs(t)(j), l.ctrlDown(j), l.ctrlGain(j), l.ctrlForget(j), c.gateRank)
            case _ =>
              row
          val norm = if swa then layer.attnNorm else inputNorm(layer, j)
          Inkling2Ops.rmsNorm(gated, norm, c.rmsEps)
        }
        (normed(0), normed(1), normed(2))

  /** The input norm a full layer applies before its query, key or value projection. */
  private def inputNorm(layer: Inkling2Layer, j: Int): Option[Array[Float]] =
    Vector(layer.attnQInpNorm, layer.attnKInpNorm, layer.attnVInpNorm)(j)

  /** The elementwise sum of two vectors, as the reference adds its residuals. */
  private def add(a: Array[Float], b: Array[Float]): Array[Float] =
    val out = new Array[Float](a.length)
    loop(a.length) { i => out(i) = a(i) + b(i) }
    out
