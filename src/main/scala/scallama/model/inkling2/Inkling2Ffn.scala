package scallama.model.inkling2

import scallama.{loop, sumOf, topIndices}
import scallama.backend.Routing

/** The routed feed-forward of one token of the inkling2 loop family: the router that scores
  * every expert with a sigmoid and picks the best few, the gated activation of each chosen
  * expert, and the static short convolution that follows the mixture. Every accumulation
  * runs in double precision and is rounded once per vector.
  */
object Inkling2Ffn:

  /** The mixture of the layer's best experts, for one token `x` — the output of
    * `ffn_norm`. The router scores each expert with `sigmoid(ffn_gate_inp · x)`, adds the
    * file's bias to choose but never to weigh, normalizes the unbiased probabilities and
    * sums the experts' answers weighted by them. The count and the width of the experts
    * are the layer's own, which the file may give per layer.
    */
  def experts(c: Inkling2Config, layer: Inkling2Layer, x: Array[Float]): Array[Float] =
    val logits = Inkling2Ops.matvec(layer.ffnGateInp, c.nEmbd, c.nExpert, x)
    val probs  = logits.map(Inkling2Ops.sigmoid)
    // The scores the selection runs on: the probabilities, plus the bias a file may give.
    val ranked =
      layer.expProbsB match
        case Some(bias) => probs.zip(bias).map((p, b) => p + b)
        case None       => probs
    val chosen = topIndices(ranked, layer.nExpertUsed)

    // The weights are the unbiased probabilities of the chosen experts, normalized so they
    // add to one (the epsilon only guards an empty sum), then scaled when the file says so.
    val total   = sumOf(chosen.length)(i => probs(chosen(i)).toDouble) + Routing.ShareEps
    val weights = chosen.map { e =>
      val w = probs(e).toDouble / total
      if layer.expertWeightsScale != 0f && layer.expertWeightsScale != 1f then w * layer.expertWeightsScale else w
    }

    val answers = chosen.map(answer(layer, x, _, c))
    val out     = new Array[Float](c.nEmbd)
    loop(c.nEmbd) { i =>
      out(i) = sumOf(answers.length) { j => weights(j) * answers(j)(i) }.toFloat
    }
    out

  /** By how much the last expert a token chooses is ahead of the best it leaves out, in the
    * scores the choice is made by. A model computed in less precision than this reference
    * can choose otherwise where that is next to nothing; a layer that uses all its experts
    * has no choice to make.
    */
  def clearance(c: Inkling2Config, layer: Inkling2Layer, x: Array[Float]): Float =
    val probs  = Inkling2Ops.matvec(layer.ffnGateInp, c.nEmbd, c.nExpert, x).map(Inkling2Ops.sigmoid)
    val ranked = layer.expProbsB.fold(probs)(bias => probs.zip(bias).map((p, b) => p + b)).sorted(using Ordering[Float].reverse)
    if layer.nExpertUsed >= ranked.length then Float.PositiveInfinity else ranked(layer.nExpertUsed - 1) - ranked(layer.nExpertUsed)

  /** The answer of expert `e` to one token `x`: the gate and up projections read from the
    * expert's slice of `ffnGateUpExps`, squeezed through the family's gated activation, and
    * projected back by the expert's slice of `ffnDownExps`.
    */
  private def answer(layer: Inkling2Layer, x: Array[Float], e: Int, c: Inkling2Config): Array[Float] =
    val gu   = Inkling2Ops.matvec(layer.ffnGateUpExps, c.nEmbd, 2 * layer.nFfExp, x, e * 2 * layer.nFfExp * c.nEmbd)
    val y    = new Array[Float](layer.nFfExp)
    loop(layer.nFfExp) { i =>
      y(i) = Inkling2Ops.situ(gu(i), gu(layer.nFfExp + i), c.situBeta, c.situLinearBeta)
    }
    Inkling2Ops.matvec(layer.ffnDownExps, layer.nFfExp, c.nEmbd, y, e * c.nEmbd * layer.nFfExp)

  /** The static short convolution after the experts, whose state channels start after the
    * keys', the values' and the attention-output channels of the layer slot.
    */
  def postConv(c: Inkling2Config, layer: Inkling2Layer, cur: IndexedSeq[Array[Float]],
      history: Array[Float]): (IndexedSeq[Array[Float]], Array[Float]) =
    Inkling2Conv.convolve(
      cur,
      layer.ffnPostConv,
      None,
      c.headDim,
      history,
      2 * c.nHeadKv * c.headDim + c.nEmbd,
      c.nConv,
    )
